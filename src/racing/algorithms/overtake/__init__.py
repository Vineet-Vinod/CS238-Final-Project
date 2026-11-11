import math

from pydantic import Field, JsonValue

from racing.algorithms.catch_up import CatchUpDriver
from racing.algorithms.catch_up import Options as CatchUpOptions
from racing.algorithms.hill_climb import FollowingDriver
from racing.helpers.config import DriverConfig, RaceConfig
from racing.helpers.line import RacingLineDriver
from racing.helpers.policy import load
from racing.helpers.racing_dataclasses import Action, Observation, Policy, PolicyContext
from racing.helpers.session import main as run_cli
from racing.helpers.simulator import Simulator


class Options(CatchUpOptions):
    catch_up_pace: float = Field(default=0.98, gt=0, le=1)
    headway: float = Field(default=0.2, ge=0.1, le=3)
    gap_metres: float = Field(default=3, ge=3, le=30)
    trigger_metres: float = Field(default=25, ge=10, le=180)
    pass_offset_metres: float = Field(default=2.5, ge=2.0, le=5)
    lane_change_metres: float = Field(default=100, ge=50, le=300)
    pass_lane_metres: float = Field(default=300, ge=100, le=600)
    merge_ahead_metres: float = Field(default=10, ge=5, le=30)


class OvertakingDriver(CatchUpDriver):
    """Use a fixed side path to pass on a straight, then merge back onto the racing line."""

    def __init__(
        self,
        policy: Policy,
        plan: list[tuple[float, float, float]],
        tuning: dict[str, float | list[float]],
        options: Options,
    ) -> None:
        super().__init__(policy, plan, tuning, options)
        self.trigger_metres = options.trigger_metres
        self.pass_offset_metres = options.pass_offset_metres
        self.lane_change_metres = options.lane_change_metres
        self.pass_lane_metres = options.pass_lane_metres
        self.merge_ahead_metres = options.merge_ahead_metres
        self.mode = "follow"
        self.target = ""
        self.pass_side = 0.0
        self.pass_start = 0.0
        self.completed_passes = 0
        self.pass_succeeded = False

    def _node(self, station: float) -> tuple[int, int, float]:
        coordinate = station % self.policy.lap_length / self.policy.lap_length * len(self.policy.nodes)
        first = int(coordinate) % len(self.policy.nodes)
        return first, (first + 1) % len(self.policy.nodes), coordinate - math.floor(coordinate)

    def _room(self, station: float, side: float) -> float:
        first, second, blend = self._node(station)
        a, b = self.policy.nodes[first], self.policy.nodes[second]
        if side > 0:
            first_room, second_room = a.left - a.offset, b.left - b.offset
        else:
            first_room, second_room = a.right + a.offset, b.right + b.offset
        return first_room + (second_room - first_room) * blend

    @property
    def maneuver_metres(self) -> float:
        return 2 * self.lane_change_metres + self.pass_lane_metres

    def _profile(self, station: float) -> float:
        if self.mode != "pass":
            return 0.0
        distance = (station - self.pass_start) % self.policy.lap_length
        if distance < self.lane_change_metres:
            return 0.5 - 0.5 * math.cos(math.pi * distance / self.lane_change_metres)
        if distance < self.lane_change_metres + self.pass_lane_metres:
            return 1.0
        if distance < self.maneuver_metres:
            merge = (distance - self.lane_change_metres - self.pass_lane_metres) / self.lane_change_metres
            return 0.5 + 0.5 * math.cos(math.pi * merge)
        return 0.0

    def _choose_side(self, station: float) -> float:
        best_side, best_clearance = 0.0, -math.inf
        for side in (-1.0, 1.0):
            clearance = math.inf
            for distance in range(0, int(self.maneuver_metres) + 1, 25):
                factor = self._profile_at_distance(float(distance))
                clearance = min(clearance, self._room(station + distance, side) - factor * self.pass_offset_metres)
            if clearance > best_clearance:
                best_side, best_clearance = side, clearance
        return best_side if best_clearance >= 0.25 else 0.0

    def _profile_at_distance(self, distance: float) -> float:
        if distance < self.lane_change_metres:
            return 0.5 - 0.5 * math.cos(math.pi * distance / self.lane_change_metres)
        if distance < self.lane_change_metres + self.pass_lane_metres:
            return 1.0
        if distance < self.maneuver_metres:
            merge = (distance - self.lane_change_metres - self.pass_lane_metres) / self.lane_change_metres
            return 0.5 + 0.5 * math.cos(math.pi * merge)
        return 0.0

    def sample(self, station: float) -> tuple[float, float, float]:
        x, y, speed = super().sample(station)
        first, second, blend = self._node(station)
        a, b = self.policy.nodes[first], self.policy.nodes[second]
        tangent_x = a.tangent_x + (b.tangent_x - a.tangent_x) * blend
        tangent_y = a.tangent_y + (b.tangent_y - a.tangent_y) * blend
        magnitude = max(0.001, math.hypot(tangent_x, tangent_y))
        tangent_x, tangent_y = tangent_x / magnitude, tangent_y / magnitude
        offset = self.pass_side * self.pass_offset_metres * self._profile(station)
        return x - tangent_y * offset, y + tangent_x * offset, speed

    def _distance(self, observation: Observation, name: str) -> float | None:
        car = observation.ego
        for opponent in observation.opponents:
            if opponent.name == name:
                return (opponent.state.station - car.station + car.lap_length / 2) % car.lap_length - car.lap_length / 2
        return None

    def act(self, observation: Observation) -> Action:
        self.pace = self.safe_pace
        safe_action = FollowingDriver.act(self, observation)
        car = observation.ego
        catch_action = safe_action
        if car.completed_laps >= self.warmup_laps:
            self.pace = self.catch_up_pace
            try:
                catch_action = FollowingDriver.act(self, observation)
            finally:
                self.pace = self.safe_pace

        if self.mode == "follow" and car.completed_laps >= self.warmup_laps and (
            abs(catch_action.steer) <= self.straight_steer
        ):
            candidates = []
            for opponent in observation.opponents:
                distance = (opponent.state.station - car.station + car.lap_length / 2) % car.lap_length
                distance -= car.lap_length / 2
                if 0 < distance <= self.trigger_metres:
                    candidates.append((distance, opponent.name))
            if candidates:
                _, name = min(candidates)
                side = self._choose_side(car.station)
                if side:
                    self.mode = "pass"
                    self.target = name
                    self.pass_side = side
                    self.pass_start = car.station
                    self.pass_succeeded = False

        target_distance = self._distance(observation, self.target) if self.target else None
        if self.mode == "pass" and target_distance is not None and target_distance < -self.merge_ahead_metres and (
            not self.pass_succeeded
        ):
            self.completed_passes += 1
            self.pass_succeeded = True

        maneuver_distance = (car.station - self.pass_start) % car.lap_length if self.mode == "pass" else 0.0
        if self.mode == "pass" and maneuver_distance >= self.maneuver_metres:
            self.mode = "follow"
            self.target = ""
            self.pass_side = 0.0

        if self.mode == "pass":
            self.pace = self.catch_up_pace
            try:
                if self._profile(car.station) < 0.9:
                    action = FollowingDriver.act(self, observation)
                else:
                    action = RacingLineDriver.act(self, observation)
                return action
            finally:
                self.pace = self.safe_pace
        return catch_action


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> OvertakingDriver:
    options = Options.model_validate(parameters)
    with Simulator(context.data) as simulator:
        policy = load(options.line, simulator)
        return OvertakingDriver(policy, simulator.plan(), simulator.tuning(), options)


def race_config() -> RaceConfig:
    racers = (
        DriverConfig(
            name="leader",
            algorithm="racing.algorithms.hill_climb:make_driver",
            parameters={"pace": 0.88},
        ),
        DriverConfig(name="overtaker", algorithm="racing.algorithms.overtake:make_driver"),
    )
    return RaceConfig(racers=racers, laps=3, follow=racers[-1].name)


def main() -> int:
    return run_cli(race_config())
