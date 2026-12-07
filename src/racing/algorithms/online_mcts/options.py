from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from racing.helpers.config import ROOT

LATERAL_ACCELERATION = 1.78 * 9.80665 * 1.05 * 0.97
DOWNFORCE_GAIN = 1.65
DECISION_SECONDS = 0.1
MIN_LINE_CHANGE_SECONDS = 0.1
LEADER_SPEED_RAMP_SECONDS = 3.0
PASS_CLEARANCE_M = 25.0
OPPONENT_SWITCH_RATE = 0.15
LEADER_PACES = tuple(step / 20 for step in range(5, 21))


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    line: Path = ROOT / "Content/Data/silverstone.ffline"
    trajectories: int = Field(default=13, ge=4, le=13)
    budget_ms: float = Field(default=4, ge=0, le=20)
    normal_speed_kmh: float = Field(default=319, ge=100, le=400)
    boost_speed_kmh: float = Field(default=352, ge=100, le=400)

    @model_validator(mode="after")
    def validate_options(self) -> Self:
        if self.boost_speed_kmh < self.normal_speed_kmh:
            raise ValueError("Boost speed must be at least the normal speed")
        return self
