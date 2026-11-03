import math

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from racing.helpers.drivers import clamp
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext


class PreviewOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    speed_kph: float = Field(default=100, ge=10, le=200)


class PreviewDriver:
    """Small custom-policy example using only the observation's five track points."""

    def __init__(self, options: PreviewOptions) -> None:
        self.speed = options.speed_kph / 3.6

    def act(self, observation: Observation) -> Action:
        car = observation.ego
        target = observation.preview[2]
        error = math.atan2(target.y - car.y, target.x - car.x) - car.heading
        steer = clamp(math.sin(error) * 2.5 - car.yaw_rate * 0.1, -1, 1)
        difference = self.speed - car.speed
        return Action(steer, clamp(difference / 5), clamp(-difference / 10))


def make_preview_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> PreviewDriver:
    return PreviewDriver(PreviewOptions.model_validate(parameters))
