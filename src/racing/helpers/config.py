from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

ROOT = Path(__file__).resolve().parents[3]


class DriverConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    algorithm: str = "racing_line"
    line: Path | None = None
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
    grid: Literal["single_file", "staggered"] = "single_file"
    seed: int = Field(default=42, ge=0, le=4294967295)
    seconds: float = Field(default=900, gt=0, le=43200)
    output: Path = ROOT / "Build/racing/session"
    data: Path = ROOT / "Content/Data"
    collisions: Literal["dnf", "ghost"] = "dnf"
    fail_on_invalid: bool = False
    opponent_range: float = Field(default=200, gt=0, le=10000)
    follow: str | None = None
    start_paused: bool = False
    automatic_gears: bool = False
    telemetry: bool = True

    @model_validator(mode="after")
    def validate_race(self) -> Self:
        self.output.resolve().relative_to(ROOT / "Build")
        names = [racer.name for racer in self.racers]
        if len(names) != len(set(names)):
            raise ValueError("Racer names must be unique")
        humans = [racer.name for racer in self.racers if racer.algorithm == "human"]
        if len(humans) > 1:
            raise ValueError("Only one local human is supported")
        if humans and self.mode != "live":
            raise ValueError("Human racers require live mode")
        if self.start_paused and self.mode != "live":
            raise ValueError("Starting paused requires live mode")
        if self.automatic_gears and not humans:
            raise ValueError("Automatic gears require a human racer")
        if self.follow is not None and self.follow not in names:
            raise ValueError("follow must name a configured racer")
        if humans and self.follow is not None and self.follow != humans[0]:
            raise ValueError("Follow the human racer when a human is configured")
        return self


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


class Evaluation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", frozen=True)
    valid: bool
    outlap_seconds: float
    pushlap_seconds: float
    inlap_seconds: float
    simulated_seconds: float
    distance_metres: float
    completed_laps: int = Field(ge=0, le=3)
    maximum_tracking_error_metres: float
    failure_station_metres: float
    failure: str
    score: float
