from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


class Options(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", frozen=True)
    command: Literal["initialize", "evaluate", "train"]
    data: Path = ROOT / "Content/Generated/Data"
    output: Path = ROOT / "build/racing/baseline"
    line: Path | None = None
    evaluations: int = Field(default=1000000, ge=1, le=1000000)
    sweeps: int = Field(default=600, ge=0, le=20000)
    nodes: int = Field(default=768, ge=64, le=4096)
    seed: int = Field(default=42, ge=0, le=4294967295)
    seconds: float = Field(default=60.0, gt=0, le=43200)
    lateral_safety: float = Field(default=0.82, ge=0.2, le=2.0)
    braking_safety: float = Field(default=0.65, ge=0.1, le=1.0)
    distance_weight: float = Field(default=0.0, ge=0, le=0.01)
    mutation_scale: float = Field(default=1.0, ge=0.05, le=2.0)
    feedforward: float | None = Field(default=None, ge=0, le=1)
    centreline: bool = False
    uniform_grip: bool = False
    telemetry: bool = False
    report: bool = False

    @model_validator(mode="after")
    def validate_run(self) -> Self:
        self.output.resolve().relative_to(ROOT)
        if self.report and self.command != "evaluate":
            raise ValueError("--report is only available for evaluation")
        return self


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
