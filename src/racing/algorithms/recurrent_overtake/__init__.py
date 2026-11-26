"""Independent tactical overtaking controller; learning selects tactics, not pedals."""
import math
from dataclasses import dataclass, replace
from typing import Literal

from racing.helpers.config import ROOT
from racing.helpers.drivers import clamp
from racing.helpers.line import RacingLineDriver
from racing.helpers.policy import load
from racing.helpers.racing_dataclasses import Action, CarState, Node, Observation, Opponent
from racing.helpers.simulator import Simulator

TACTICS = ("follow", "prepare", "pass_left", "pass_right")
Defender = Literal["hold", "protect_left", "protect_right", "reactive"]


@dataclass(frozen=True)
class Settings:
    pace: float = 0.9
    lateral_speed: float = 3.0
    pass_offset: float = 3.2
    pass_timeout: float = 12.0
    clearance: float = 9.0
    headway: float = 0.20


DEFAULT_SETTINGS = Settings()


def gap(observation: Observation) -> float:
    if not observation.opponents:
        return 200.0
    return track_gap(observation.ego, observation.opponents[0].state)


def track_gap(ego: CarState, other: CarState) -> float:
    return (other.station - ego.station + ego.lap_length / 2) % ego.lap_length - ego.lap_length / 2


class TrackDriver(RacingLineDriver):
    def __init__(self, simulator: Simulator, pace: float) -> None:
        policy = load(ROOT / "Content/Data/silverstone.ffline", simulator)
        super().__init__(policy, simulator.plan(), simulator.tuning(), pace)

    def node(self, station: float) -> Node:
        return self.policy.nodes[int(station % self.policy.lap_length / self.policy.lap_length
                                     * len(self.policy.nodes)) % len(self.policy.nodes)]

    def room(self, station: float) -> tuple[float, float]:
        # Node limits already include the vehicle footprint; leave an additional margin.
        nodes = [self.node(station + distance) for distance in range(0, 151, 10)]
        return (min(n.left - n.offset for n in nodes) - 0.4,
                min(n.right + n.offset for n in nodes) - 0.4)


class TacticalDriver(TrackDriver):
    def __init__(self, simulator: Simulator, settings: Settings = DEFAULT_SETTINGS) -> None:
        super().__init__(simulator, settings.pace)
        self.settings = settings
        self.offset = 0.0
        self.tactic = 0
        self.started = -100.0
        self.abort_count = 0
        self.merging = False
        self.diagnostics: dict[str, int] = {}
        self._path_start = 0.0
        self._path_origin = 0.0
        self._path_end = 0.0
        self._path_length = 1.0
        self._pass_target = 0.0
        self.opponent_history: dict[str, tuple[float, float, float]] = {}
        self.target_id: str | None = None
        self.target_epoch = 0
        self._locked_target: str | None = None
        self._cleared = False
        self.pass_merged = False

    def refresh_target(self, observation: Observation) -> Opponent | None:
        if self._locked_target is not None:
            target = next((o for o in observation.opponents if o.name == self._locked_target), None)
        else:
            ahead = [(track_gap(observation.ego, o.state), o.name, o) for o in observation.opponents]
            closest = min((entry for entry in ahead if entry[0] > 0), default=None,
                          key=lambda entry: (entry[0], entry[1]))
            target = closest[2] if closest else None
        name = target.name if target else None
        if name != self.target_id:
            self.target_id = name
            self.target_epoch += 1
        return target

    def separation(self, observation: Observation) -> float | None:
        target = self.refresh_target(observation)
        return track_gap(observation.ego, target.state) if target else None

    def corridor_blocked(self, observation: Observation, destination: float,
                         skip: str | None = None, *, sweep: bool = True) -> bool:
        car = observation.ego
        start = car.lane - self.reference_lane(car.station)
        low, high = sorted((start, destination)) if sweep else (destination, destination)
        for opponent in observation.opponents:
            if opponent.name == skip:
                continue
            other = opponent.state
            distance = track_gap(car, other)
            relative_lane = other.lane - self.reference_lane(other.station)
            history = self.opponent_history.get(opponent.name)
            lateral_rate = history[2] if history and 0 <= observation.time - history[0] <= .5 else 0.0
            if sweep and abs(distance) <= 16:
                # At overlap, compare physical lanes rather than two different line offsets.
                relative_lane = other.lane - self.reference_lane(car.station)
            future_gap = distance + (other.speed - car.speed) * .8
            if min(distance, future_gap) <= 10 and max(distance, future_gap) >= -10:
                future_lane = relative_lane + lateral_rate * .8
                if min(relative_lane, future_lane) <= high + 2.3 and max(relative_lane, future_lane) >= low - 2.3:
                    return True
        return False

    def count(self, name: str) -> None:
        self.diagnostics[name] = self.diagnostics.get(name, 0) + 1

    def mask(self, observation: Observation) -> tuple[bool, bool, bool, bool]:
        separation = self.separation(observation)
        if separation is None or self.merging:
            return True, True, False, False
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
            allowed.append(abs(target) <= 4.5 and room_ok and corner_ok
                           and not self.corridor_blocked(observation, target, self.target_id))
            if self.tactic == side and allowed[-1]:
                # The target itself can close the chosen lane after commitment.
                allowed[-1] = not self.corridor_blocked(observation, target, sweep=False)
        return True, True, allowed[0], allowed[1]

    def decision_mask(self, observation: Observation) -> tuple[bool, bool, bool, bool]:
        mask = self.mask(observation)
        if self.tactic >= 2:
            if not mask[self.tactic]:
                return True, True, False, False
            return False, False, self.tactic == 2, self.tactic == 3
        return mask

    def select(self, tactic: int, observation: Observation) -> int:
        self.count("decisions")
        if tactic not in range(4):
            raise ValueError("Tactic must be one of four action indices")
        if self.tactic >= 2 and self.mask(observation)[self.tactic]:
            return self.tactic
        allowed = self.decision_mask(observation)
        if not allowed[tactic]:
            self.count("masked_choices")
        chosen = tactic if allowed[tactic] else 0
        if chosen != self.tactic:
            self.started = observation.time
        if self.tactic >= 2 and chosen < 2:
            separation = self.separation(observation)
            cleared = separation is not None and separation < -self.settings.clearance
            self.count("merge_clearance" if cleared else "abort_target_lost" if separation is None else "abort_room")
            self.abort_count += int(not cleared)
            self.merging = True
            self._cleared = cleared
        if chosen >= 2 and chosen != self.tactic:
            self._pass_target = self.candidate(observation, chosen)
            self._locked_target = self.target_id
            self._cleared = self.pass_merged = False
            self.count("pass_starts")
        self.tactic = chosen
        return chosen

    def sample(self, station: float) -> tuple[float, float, float]:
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
        target = self.refresh_target(observation)
        if target is None:
            raise ValueError("A pass needs a visible target")
        other = target.state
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

    def act(self, observation: Observation) -> Action:
        self.count("physics_steps")
        car = observation.ego
        separation = self.separation(observation)
        if self.tactic >= 2:
            self.count("passing_steps")
            reason = ""
            if separation is None:
                reason = "target_lost"
            elif separation < -self.settings.clearance:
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
                self._cleared = reason == "completed"
        target = self._pass_target if self.tactic >= 2 else 0.0
        # Preserve separation while physically overlapped; brake until a merge gap opens.
        target_overlap = separation is not None and abs(separation) < self.settings.clearance
        if (abs(target) < .2 and abs(self.offset) > .15
                and (target_overlap or self.corridor_blocked(observation, 0.0))):
            target = self.offset
            self.count("merge_wait_steps")
        self.plan_target(target, observation)
        self.offset = self.path_offset(car.station)
        if (self.merging and abs(self.offset) < .15
                and abs(car.lane - self.reference_lane(car.station)) <= 1.0):
            self.pass_merged = (self._cleared and separation is not None
                                and separation <= -self.settings.clearance)
            self.merging = False
            self._locked_target = None
        action = super().act(observation)
        throttle, brake = action.throttle, action.brake
        for opponent in observation.opponents:
            other = opponent.state
            distance = track_gap(car, other)
            # Check the swept lane corridor over the next 0.6 s, including the planned lane change.
            relative_lane = other.lane - self.reference_lane(other.station)
            history = self.opponent_history.get(opponent.name)
            lateral_rate = 0.0
            if history is not None and 0 < observation.time - history[0] <= .5:
                measured = (relative_lane - history[1]) / (observation.time - history[0])
                lateral_rate = clamp(.98 * history[2] + .02 * measured, -3, 3)
            self.opponent_history[opponent.name] = (observation.time, relative_lane, lateral_rate)
            if distance <= 0:
                # Alongside and closing traffic is handled by the corridor guard, not lead-car braking.
                continue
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
            desired = 4 + max(0, car.speed) * self.settings.headway + closing ** 2 / 20
            if self.tactic == 1:
                desired += 12
            difference = other.speed + (distance - 5 - desired) - car.speed
            throttle = min(throttle, clamp(difference / 5))
            brake = max(brake, clamp(-difference / 12))
        if throttle < action.throttle or brake > action.brake:
            self.count("shield_steps")
        return replace(action, throttle=throttle, brake=brake)


class Features:
    """Fixed physical scales; no fitted statistics or defender labels leak across splits."""
    def __init__(self) -> None:
        self.previous_lane: float | None = None
        self.target_epoch: int | None = None
        self.reset = True

    def encode(self, observation: Observation, driver: TacticalDriver) -> list[float]:
        ego = observation.ego
        target = driver.refresh_target(observation)
        other = target.state if target else None
        self.reset = self.target_epoch != driver.target_epoch
        self.target_epoch = driver.target_epoch
        if self.reset:
            self.previous_lane = None
        lane = other.lane - driver.node(other.station).offset if other else 0.0
        delta = lane - self.previous_lane if other and self.previous_lane is not None else 0.0
        self.previous_lane = lane if other else None
        left, right = driver.room(ego.station)
        phase = 2 * math.pi * ego.station / ego.lap_length
        heading = (other.heading - ego.heading) if other else 0.0
        values = [float(other is not None), track_gap(ego, other) / 100 if other else 0.0,
                  (ego.speed - other.speed) / 30 if other else 0.0, ego.speed / 100,
                  other.speed / 100 if other else 0.0,
                  (ego.lane - driver.node(ego.station).offset) / 10, lane / 10, delta / 3,
                  math.sin(heading) if other else 0.0, math.cos(heading) if other else 0.0,
                  left / 10, right / 10, math.sin(phase), math.cos(phase), driver.offset / 5]
        values.extend(driver.sample(ego.station + distance)[2] / 100 for distance in (0, 50, 100))
        values.extend(float(driver.tactic == index) for index in range(4))
        return [clamp(value, -5, 5) for value in values]
