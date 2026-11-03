from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from racing.options import ROOT


class DriverConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    algorithm: str = "racing_line"
    line: Path = ROOT / "Content/AI/silverstone.ffline"
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_algorithm(self) -> Self:
        if self.algorithm not in ("racing_line", "follow_line", "human", "brake") and self.algorithm.count(":") != 1:
            raise ValueError("Use racing_line, follow_line, brake, human or module:factory for algorithm")
        return self


class RaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    racers: tuple[DriverConfig, ...] = Field(default=(DriverConfig(name="baseline"),), min_length=1, max_length=16)
    laps: int = Field(default=3, ge=1, le=10000)
    mode: Literal["headless", "live"] = "headless"
    seed: int = Field(default=42, ge=0, le=4294967295)
    seconds: float = Field(default=900, gt=0, le=43200)
    output: Path = ROOT / "build/racing/session"
    data: Path = ROOT / "Content/Generated/Data"
    collisions: Literal["dnf", "ghost"] = "dnf"
    fail_on_invalid: bool = False
    opponent_range: float = Field(default=200, gt=0, le=10000)
    follow: str | None = None
    telemetry: bool = True

    @model_validator(mode="after")
    def validate_race(self) -> Self:
        self.output.resolve().relative_to(ROOT)
        names = [racer.name for racer in self.racers]
        if len(names) != len(set(names)):
            raise ValueError("Racer names must be unique")
        humans = [racer.name for racer in self.racers if racer.algorithm == "human"]
        if len(humans) > 1:
            raise ValueError("Only one local human is supported")
        if humans and self.mode != "live":
            raise ValueError("Human racers require live mode")
        if self.follow is not None and self.follow not in names:
            raise ValueError("follow must name a configured racer")
        if humans and self.follow is not None and self.follow != humans[0]:
            raise ValueError("Follow the human racer when a human is configured")
        return self


class RacingLineOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    pace: float = Field(default=1.0, gt=0, le=1.0)


class FollowingOptions(RacingLineOptions):
    pace: float = Field(default=0.95, gt=0, le=1.0)
    headway: float = Field(default=0.8, ge=0.3, le=3)
    gap_metres: float = Field(default=6, ge=3, le=30)


class HumanInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    steer: float = Field(ge=-1, le=1)
    throttle: float = Field(ge=0, le=1)
    brake: float = Field(ge=0, le=1)
    automatic: bool
    shift_up: bool
    shift_down: bool
    paused: bool


class LapResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seconds: float
    valid: bool


class DriverResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    algorithm: str
    laps: tuple[LapResult, ...]
    finished: bool
    failure: str
    elapsed_seconds: float
    distance_metres: float
    contact_count: int


class RaceResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: int
    steps: int
    simulated_seconds: float
    reason: str
    racers: tuple[DriverResult, ...]
