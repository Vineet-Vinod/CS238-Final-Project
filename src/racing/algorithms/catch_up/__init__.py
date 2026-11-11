from typing import Self

from pydantic import Field, JsonValue, model_validator

from racing.algorithms.hill_climb import FollowingDriver
from racing.algorithms.hill_climb import Options as FollowingOptions
from racing.helpers.config import DriverConfig, RaceConfig
from racing.helpers.policy import load
from racing.helpers.racing_dataclasses import Action, Observation, Policy, PolicyContext
from racing.helpers.session import main as run_cli
from racing.helpers.simulator import Simulator


class Options(FollowingOptions):
    catch_up_pace: float = Field(default=1.0, gt=0, le=1)
    straight_steer: float = Field(default=0.2, gt=0, le=0.5)
    warmup_laps: int = Field(default=1, ge=0, le=10)

    @model_validator(mode="after")
    def validate_catch_up_pace(self) -> Self:
        if self.catch_up_pace <= self.pace:
            raise ValueError("catch_up_pace must be greater than pace")
        return self


class CatchUpDriver(FollowingDriver):
    """Follow traffic at the safe pace, using full pace on straights after the warmup lap."""

    def __init__(
        self,
        policy: Policy,
        plan: list[tuple[float, float, float]],
        tuning: dict[str, float | list[float]],
        options: Options,
    ) -> None:
        super().__init__(policy, plan, tuning, options)
        self.safe_pace = options.pace
        self.catch_up_pace = options.catch_up_pace
        self.straight_steer = options.straight_steer
        self.warmup_laps = options.warmup_laps

    def act(self, observation: Observation) -> Action:
        self.pace = self.safe_pace
        safe_action = super().act(observation)
        if observation.ego.completed_laps < self.warmup_laps or abs(safe_action.steer) > self.straight_steer:
            return safe_action

        self.pace = self.catch_up_pace
        try:
            return super().act(observation)
        finally:
            self.pace = self.safe_pace


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> CatchUpDriver:
    options = Options.model_validate(parameters)
    with Simulator(context.data) as simulator:
        policy = load(options.line, simulator)
        return CatchUpDriver(policy, simulator.plan(), simulator.tuning(), options)


def race_config() -> RaceConfig:
    racers = (
        DriverConfig(name="leader", algorithm="racing.algorithms.hill_climb:make_driver"),
        DriverConfig(name="catch-up", algorithm="racing.algorithms.catch_up:make_driver"),
    )
    return RaceConfig(racers=racers, laps=3, follow=racers[-1].name)


def main() -> int:
    return run_cli(race_config())
