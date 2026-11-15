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
    pace: float = 0.9
    lateral_speed: float = 1.5
    pass_offset: float = 3.0
    commitment_seconds: float = 1.5
    pass_timeout: float = 12.0
    clearance: float = 9.0
    headway: float = 0.65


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

    def node(self, station: float) -> Node:
        return self.policy.nodes[int(station % self.policy.lap_length / self.policy.lap_length
                                     * len(self.policy.nodes)) % len(self.policy.nodes)]

    def room(self, station: float) -> tuple[float, float]:
        # Node limits already include the vehicle footprint; leave an additional margin.
        nodes = [self.node(station + distance) for distance in range(0, 151, 10)]
        return (min(n.left - n.offset for n in nodes) - 0.4,
                min(n.right + n.offset for n in nodes) - 0.4)

    def mask(self, observation: Observation) -> tuple[bool, bool, bool, bool]:
        left, right = self.room(observation.ego.station)
        return True, True, left >= self.settings.pass_offset, right >= self.settings.pass_offset

    def decision_mask(self, observation: Observation) -> tuple[bool, bool, bool, bool]:
        mask = self.mask(observation)
        if (self.tactic >= 2 and mask[self.tactic]
                and observation.time - self.started < self.settings.commitment_seconds):
            return (self.tactic == 0, self.tactic == 1, self.tactic == 2, self.tactic == 3)
        return mask

    def select(self, tactic: int, observation: Observation) -> int:
        if tactic not in range(4):
            raise ValueError("Tactic must be one of four action indices")
        if (self.tactic >= 2 and self.mask(observation)[self.tactic]
                and observation.time - self.started < self.settings.commitment_seconds):
            return self.tactic
        chosen = tactic if self.mask(observation)[tactic] else 0
        if chosen != self.tactic:
            self.started = observation.time
        self.tactic = chosen
        return chosen

    def sample(self, station: float) -> tuple[float, float, float]:
        x, y, speed = super().sample(station)
        node = self.node(station)
        return x - node.tangent_y * self.offset, y + node.tangent_x * self.offset, speed * (1 - 0.025 * abs(self.offset))

    def act(self, observation: Observation) -> Action:
        passing = self.tactic >= 2
        separation = gap(observation)
        unsafe = passing and (not self.mask(observation)[self.tactic]
                              or observation.time - self.started > self.settings.pass_timeout)
        if unsafe or (passing and not self.is_defender and separation < -self.settings.clearance):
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
        return replace(action, throttle=throttle, brake=brake)


class ScriptedDefender(TacticalDriver):
    def __init__(self, simulator: Simulator, kind: Defender, pace: float) -> None:
        super().__init__(simulator, Settings(pace=pace, lateral_speed=0.65, pass_offset=2.5))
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
