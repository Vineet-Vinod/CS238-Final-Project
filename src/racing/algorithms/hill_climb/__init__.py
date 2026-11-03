from pydantic import Field, JsonValue

from racing.helpers.config import DriverConfig, RaceConfig
from racing.helpers.drivers import clamp
from racing.helpers.line import RacingLineDriver
from racing.helpers.options import RacingLineOptions
from racing.helpers.policy import load
from racing.helpers.racing_dataclasses import Action, Observation, Policy, PolicyContext
from racing.helpers.session import main as run_cli
from racing.helpers.simulator import Simulator

CAR_LENGTH_METRES = 83.6 / 17.0


class Options(RacingLineOptions):
    pace: float = Field(default=0.95, gt=0, le=1)
    headway: float = Field(default=0.8, ge=0.3, le=3)
    gap_metres: float = Field(default=6, ge=3, le=30)


class FollowingDriver(RacingLineDriver):
    def __init__(
        self,
        policy: Policy,
        plan: list[tuple[float, float, float]],
        tuning: dict[str, float | list[float]],
        options: Options,
    ) -> None:
        super().__init__(policy, plan, tuning, options.pace)
        self.headway = options.headway
        self.gap = options.gap_metres

    def act(self, observation: Observation) -> Action:
        action = super().act(observation)
        car = observation.ego
        throttle, brake = action.throttle, action.brake
        for opponent in observation.opponents:
            other = opponent.state
            distance = (other.station - car.station + car.lap_length / 2) % car.lap_length
            distance -= car.lap_length / 2
            if distance <= 0 or abs(other.lane - car.lane) > 3:
                continue
            clearance = distance - CAR_LENGTH_METRES
            desired = self.gap + max(0.0, car.speed) * self.headway
            target = max(0.0, other.speed + (clearance - desired) * 0.8)
            difference = target - car.speed
            throttle = min(throttle, clamp(difference / 5))
            brake = max(brake, clamp(-difference / 15))
        return Action(action.steer, throttle, brake)


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> FollowingDriver:
    options = Options.model_validate(parameters)
    with Simulator(context.data) as simulator:
        policy = load(options.line, simulator)
        return FollowingDriver(policy, simulator.plan(), simulator.tuning(), options)


def race_config() -> RaceConfig:
    racers = tuple(
        DriverConfig(name=f"car-{index + 1}", algorithm="racing.algorithms.hill_climb:make_driver")
        for index in range(3)
    )
    return RaceConfig(racers=racers, laps=3, follow=racers[-1].name)


def main() -> int:
    return run_cli(race_config())
