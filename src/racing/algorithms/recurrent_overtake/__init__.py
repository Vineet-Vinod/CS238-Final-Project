"""Independent tactical overtaking controller; learning selects tactics, not pedals."""
import math
from dataclasses import dataclass, replace
from typing import Literal

from pydantic import JsonValue

from racing.helpers.drivers import clamp
from racing.helpers.line import RacingLineDriver
from racing.helpers.policy import load
from racing.helpers.racing_dataclasses import Action, Node, Observation, PolicyContext
from racing.helpers.simulator import Simulator

TACTICS = ("follow", "prepare", "pass_left", "pass_right")
Defender = Literal["hold", "protect_left", "protect_right", "reactive"]


@dataclass(frozen=True)
class Settings:
    version: int = 2
    pace: float = 0.9
    lateral_speed: float = 3.0
    pass_offset: float = 3.2
    commitment_seconds: float = 1.5
    pass_timeout: float = 12.0
    clearance: float = 9.0
    headway: float = 0.20


def gap(observation: Observation) -> float:
    if not observation.opponents:
        return 200.0
    ego = observation.ego
    other = observation.opponents[0].state
    return (other.station - ego.station + ego.lap_length / 2) % ego.lap_length - ego.lap_length / 2


DEFAULT_SETTINGS = Settings()


class TacticalDriver(RacingLineDriver):
    def __init__(self, simulator: Simulator, settings: Settings = DEFAULT_SETTINGS) -> None:
        from racing.helpers.config import ROOT

        policy = load(ROOT / "Content/Data/silverstone.ffline", simulator)
        super().__init__(policy, simulator.plan(), simulator.tuning(), settings.pace)
        self.settings = settings
        self.offset = 0.0
        self.target = 0.0
        self.tactic = 0
        self.started = -100.0
        self.abort_count = 0
        self.merging = False
        self.is_defender = False
        self.diagnostics: dict[str, int] = {}
        self._path_start = 0.0
        self._path_origin = 0.0
        self._path_end = 0.0
        self._path_length = 1.0
        self._pass_target = 0.0
        self.opponent_history: dict[str, tuple[float, float, float]] = {}

    def count(self, name: str) -> None:
        self.diagnostics[name] = self.diagnostics.get(name, 0) + 1

    def node(self, station: float) -> Node:
        return self.policy.nodes[int(station % self.policy.lap_length / self.policy.lap_length
                                     * len(self.policy.nodes)) % len(self.policy.nodes)]

    def room(self, station: float) -> tuple[float, float]:
        # Node limits already include the vehicle footprint; leave an additional margin.
        nodes = [self.node(station + distance) for distance in range(0, 151, 10)]
        return (min(n.left - n.offset for n in nodes) - 0.4,
                min(n.right + n.offset for n in nodes) - 0.4)

    def mask(self, observation: Observation) -> tuple[bool, bool, bool, bool]:
        if self.settings.version == 1:
            left, right = self.room(observation.ego.station)
            return True, True, left >= self.settings.pass_offset, right >= self.settings.pass_offset
        if not observation.opponents or self.merging:
            return True, True, False, False
        separation = gap(observation)
        if not -self.settings.clearance < separation < 100:
            return True, True, False, False
        allowed = []
        for side in (2, 3):
            target = self._pass_target if self.tactic == side else self.candidate(observation, side)
            horizon = 80 if self.tactic == side else 220
            rooms = [self.geometry(observation.ego.station + d) for d in range(0, horizon + 1, 20)]
            room_ok = abs(target) < 0.2 or all(-r - 0.3 <= target <= l - 0.3 for _, _, l, r in rooms)
            corner_ok = min(super(TacticalDriver, self).sample(observation.ego.station + d)[2]
                            for d in (20, 70, 130)) >= 50
            allowed.append(abs(target) <= 4.5 and room_ok and corner_ok)
        return True, True, allowed[0], allowed[1]

    def decision_mask(self, observation: Observation) -> tuple[bool, bool, bool, bool]:
        mask = self.mask(observation)
        if self.tactic >= 2:
            if not mask[self.tactic] and self.settings.version == 2:
                return True, True, False, False
            if mask[self.tactic] and (self.settings.version == 2 or
                                      observation.time - self.started < self.settings.commitment_seconds):
                return (False, False, self.tactic == 2, self.tactic == 3)
        return mask

    def select(self, tactic: int, observation: Observation) -> int:
        self.count("decisions")
        if tactic not in range(4):
            raise ValueError("Tactic must be one of four action indices")
        if (self.tactic >= 2 and self.mask(observation)[self.tactic]
                and (self.settings.version == 2 or observation.time - self.started < self.settings.commitment_seconds)):
            return self.tactic
        allowed = self.decision_mask(observation)
        if not allowed[tactic]:
            self.count("masked_choices")
        chosen = tactic if allowed[tactic] else 0
        if chosen != self.tactic:
            self.started = observation.time
        if self.settings.version == 2:
            if self.tactic >= 2 and chosen >= 2 and chosen != self.tactic:
                chosen = 0  # Return to the line before crossing to the opposite side.
            if self.tactic >= 2 and chosen < 2:
                reason = ("clearance" if gap(observation) < -self.settings.clearance else
                          "room" if not self.mask(observation)[self.tactic] else "policy")
                self.count("merge_clearance" if reason == "clearance" else "abort_" + reason)
                self.abort_count += int(reason != "clearance")
                self.merging = True
            if chosen >= 2 and chosen != self.tactic:
                self._pass_target = self.candidate(observation, chosen)
                self.count("pass_starts")
        self.tactic = chosen
        return chosen

    def sample(self, station: float) -> tuple[float, float, float]:
        if self.settings.version == 1:
            x, y, speed = super().sample(station)
            node = self.node(station)
            return x - node.tangent_y * self.offset, y + node.tangent_x * self.offset, speed * (1 - 0.025 * abs(self.offset))
        x, y = self.path_point(station)
        speed = super().sample(station)[2]
        if abs(self._path_end) > 0.1 or abs(self._path_origin) > 0.1:
            # Spend lateral acceleration on actual added curvature, not a blanket offset penalty.
            def curvature(points: list[tuple[float, float]]) -> float:
                a, b, c = points
                u = (b[0] - a[0], b[1] - a[1])
                v = (c[0] - b[0], c[1] - b[1])
                return abs(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])) / 8
            base = [super(TacticalDriver, self).sample(station + d)[:2] for d in (-8, 0, 8)]
            path = [self.path_point(station + d) for d in (-8, 0, 8)]
            added = max(0.0, curvature(path) - curvature(base))
            if added > 1e-6:
                speed = min(speed, math.sqrt(10.0 / added))
        return x, y, speed

    def _legacy_act(self, observation: Observation) -> Action:
        self.count("physics_steps")
        passing = self.tactic >= 2
        if passing:
            self.count("passing_steps")
        separation = gap(observation)
        unsafe = passing and (not self.mask(observation)[self.tactic]
                              or observation.time - self.started > self.settings.pass_timeout)
        if unsafe or (passing and not self.is_defender and separation < -self.settings.clearance):
            if unsafe:
                self.count("abort_room" if not self.mask(observation)[self.tactic] else "abort_timeout")
            self.abort_count += int(unsafe)
            self.tactic = 0
            self.merging = True
        requested = (0.0, 0.0, self.settings.pass_offset, -self.settings.pass_offset)[self.tactic]
        # Do not merge across an overlapping car, including after an abort.
        if abs(separation) < self.settings.clearance and abs(self.offset) > 2.5 and requested == 0:
            requested = self.offset
        self.target = requested
        maximum = self.settings.lateral_speed * observation.dt
        self.offset += clamp(self.target - self.offset, -maximum, maximum)
        self.merging = self.merging and abs(self.offset) > 0.1
        action = super().act(observation)
        throttle, brake = action.throttle, action.brake
        for opponent in observation.opponents:
            other = opponent.state
            ego = observation.ego
            distance = (other.station - ego.station + ego.lap_length / 2) % ego.lap_length - ego.lap_length / 2
            if distance <= 0 or abs(other.lane - ego.lane) > 2.8:
                continue
            desired = 6 + max(0.0, ego.speed) * self.settings.headway
            if self.tactic == 1:
                desired += 12
            target_speed = max(0.0, other.speed + (distance - 5 - desired) * 0.65)
            difference = target_speed - ego.speed
            throttle = min(throttle, clamp(difference / 5))
            brake = max(brake, clamp(-difference / 12))
        if throttle < action.throttle or brake > action.brake:
            self.count("shield_steps")
        return replace(action, throttle=throttle, brake=brake)


    def geometry(self, station: float) -> tuple[float, float, float, float]:
        coordinate = station % self.policy.lap_length / self.policy.lap_length * len(self.policy.nodes)
        index = int(coordinate)
        a, b = self.policy.nodes[index], self.policy.nodes[(index + 1) % len(self.policy.nodes)]
        t = coordinate - index
        tx, ty = a.tangent_x + t * (b.tangent_x - a.tangent_x), a.tangent_y + t * (b.tangent_y - a.tangent_y)
        norm = max(1e-6, math.hypot(tx, ty))
        left = (a.left - a.offset) * (1-t) + (b.left - b.offset) * t
        right = (a.right + a.offset) * (1-t) + (b.right + b.offset) * t
        return tx / norm, ty / norm, left, right

    def reference_lane(self, station: float) -> float:
        coordinate = station % self.policy.lap_length / self.policy.lap_length * len(self.policy.nodes)
        index = int(coordinate)
        a, b = self.policy.nodes[index], self.policy.nodes[(index + 1) % len(self.policy.nodes)]
        return a.offset + (coordinate - index) * (b.offset - a.offset)

    def candidate(self, observation: Observation, side: int) -> float:
        other = observation.opponents[0].state
        relative = other.lane - self.reference_lane(other.station)
        if side == 2:
            return max(0.0, relative + self.settings.pass_offset)
        return min(0.0, relative - self.settings.pass_offset)

    def path_offset(self, station: float) -> float:
        distance = (station - self._path_start + self.policy.lap_length / 2) % self.policy.lap_length
        distance -= self.policy.lap_length / 2
        u = clamp(distance / self._path_length)
        blend = u ** 3 * (10 - 15 * u + 6 * u ** 2)
        return self._path_origin + (self._path_end - self._path_origin) * blend

    def path_point(self, station: float) -> tuple[float, float]:
        x, y, _ = super().sample(station)
        tx, ty, left, right = self.geometry(station)
        offset = clamp(self.path_offset(station), -max(0.0, right - .15), max(0.0, left - .15))
        return x - ty * offset, y + tx * offset

    def plan_target(self, target: float, observation: Observation) -> None:
        car = observation.ego
        current = self.path_offset(car.station)
        distance = (car.station - self._path_start) % car.lap_length
        if distance >= self._path_length:
            self._path_origin = self._path_end
        if abs(target - self._path_end) < 0.1:
            return
        self._path_start = car.station
        self._path_origin = current
        self._path_end = target
        self._path_length = max(60, 1.875 * abs(target - current) * max(20, car.speed) / self.settings.lateral_speed)
        self.target = target

    def act(self, observation: Observation) -> Action:
        if self.settings.version == 1:
            return self._legacy_act(observation)
        self.count("physics_steps")
        car = observation.ego
        separation = gap(observation)
        if self.tactic >= 2:
            self.count("passing_steps")
            reason = ""
            if separation < -self.settings.clearance:
                reason = "completed"
            elif observation.time - self.started > self.settings.pass_timeout:
                reason = "timeout"
            elif not self.mask(observation)[self.tactic]:
                reason = "room"
            if reason:
                self.count("merge_clearance" if reason == "completed" else "abort_" + reason)
                self.abort_count += int(reason != "completed")
                self.tactic = 0
                self.merging = True
        target = self._pass_target if self.tactic >= 2 else 0.0
        # Preserve separation while physically overlapped; brake until a merge gap opens.
        if abs(separation) < self.settings.clearance and abs(self.offset) > 2.0 and abs(target) < .2:
            target = self.offset
            self.count("merge_wait_steps")
        self.plan_target(target, observation)
        self.offset = self.path_offset(car.station)
        if self.merging and abs(self.offset) < .15:
            self.merging = False
        action = super().act(observation)
        throttle, brake = action.throttle, action.brake
        for opponent in observation.opponents:
            other = opponent.state
            distance = (other.station - car.station + car.lap_length / 2) % car.lap_length - car.lap_length / 2
            if distance <= 0:
                continue
            # Check the swept lane corridor over the next 0.6 s, including the planned lane change.
            relative_lane = other.lane - self.reference_lane(other.station)
            history = self.opponent_history.get(opponent.name)
            lateral_rate = 0.0
            if history is not None and 0 < observation.time - history[0] <= .5:
                measured = (relative_lane - history[1]) / (observation.time - history[0])
                lateral_rate = clamp(.98 * history[2] + .02 * measured, -3, 3)
            self.opponent_history[opponent.name] = (observation.time, relative_lane, lateral_rate)
            overlaps = False
            closing = max(0.0, car.speed - other.speed)
            for t in (0.0, .3, .6):
                ego_lane = (car.lane + self.reference_lane(car.station + car.speed*t)
                            - self.reference_lane(car.station) + self.path_offset(car.station + car.speed*t)
                            - self.offset)
                other_lane = (other.lane + self.reference_lane(other.station + other.speed*t)
                              - self.reference_lane(other.station) + lateral_rate*t)
                future_gap = distance + (other.speed - car.speed)*t
                if future_gap > 8:
                    # Cars at different stations can have very different canonical lane coordinates
                    # while occupying the same racing corridor. Compare offsets at the encounter line.
                    ego_lane = car.lane - self.reference_lane(car.station) + self.path_offset(car.station + car.speed*t) - self.offset
                    other_lane = relative_lane + lateral_rate*t
                    footprint = 2.4
                else:
                    footprint = 2.4 + 2.5 * abs(math.sin(car.heading - other.heading))
                overlaps |= abs(ego_lane - other_lane) < footprint
            if not overlaps:
                continue
            closing = max(0.0, car.speed - other.speed)
            desired = 4 + max(0, car.speed) * self.settings.headway + closing ** 2 / 20
            if self.tactic == 1:
                desired += 12
            difference = other.speed + (distance - 5 - desired) - car.speed
            throttle = min(throttle, clamp(difference / 5))
            brake = max(brake, clamp(-difference / 12))
        if throttle < action.throttle or brake > action.brake:
            self.count("shield_steps")
        return replace(action, throttle=throttle, brake=brake)


class ScriptedDefender(TacticalDriver):
    def __init__(self, simulator: Simulator, kind: Defender, pace: float) -> None:
        super().__init__(simulator, Settings(version=1, pace=pace, lateral_speed=0.65, pass_offset=2.5, headway=0.65))
        self.kind = kind
        self.is_defender = True

    def act(self, observation: Observation) -> Action:
        distance = gap(observation)
        # Show a preference, return to neutral, then defend again. The type is never an input feature.
        threatened = (-65 < distance < -18 and observation.time % 12 < 5
                      and observation.ego.brake < 0.1)
        side = {"hold": 0, "protect_left": 2, "protect_right": 3, "reactive": 0}[self.kind]
        if self.kind == "reactive" and observation.opponents:
            other = observation.opponents[0].state
            side = 2 if other.lane > observation.ego.lane else 3
        self.select(side if threatened else 0, observation)
        return super().act(observation)


class Features:
    """Fixed physical scales; no fitted statistics or defender labels leak across splits."""
    def __init__(self) -> None:
        self.previous_lane: float | None = None

    def encode(self, observation: Observation, driver: TacticalDriver) -> list[float]:
        ego = observation.ego
        other = observation.opponents[0].state if observation.opponents else None
        lane = other.lane - driver.node(other.station).offset if other else 0.0
        delta = lane - self.previous_lane if other and self.previous_lane is not None else 0.0
        self.previous_lane = lane if other else None
        left, right = driver.room(ego.station)
        phase = 2 * math.pi * ego.station / ego.lap_length
        heading = (other.heading - ego.heading) if other else 0.0
        values = [float(other is not None), gap(observation) / 100 if other else 0.0,
                  (ego.speed - other.speed) / 30 if other else 0.0, ego.speed / 100,
                  other.speed / 100 if other else 0.0,
                  (ego.lane - driver.node(ego.station).offset) / 10, lane / 10, delta / 3,
                  math.sin(heading) if other else 0.0, math.cos(heading) if other else 0.0,
                  left / 10, right / 10, math.sin(phase), math.cos(phase), driver.offset / 5]
        values.extend(driver.sample(ego.station + distance)[2] / 100 for distance in (0, 50, 100))
        values.extend(float(driver.tactic == index) for index in range(4))
        return [clamp(value, -5, 5) for value in values]


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> TacticalDriver:
    if parameters:
        raise ValueError("Tactical factory currently takes no parameters; use the encounter runner")
    with Simulator(context.data) as simulator:
        return TacticalDriver(simulator)
