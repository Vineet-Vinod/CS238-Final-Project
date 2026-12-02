from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from racing.helpers.config import ROOT


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    line: Path = ROOT / "Content/Data/silverstone.ffline"
    trajectories: int = Field(default=50, ge=4, le=50)
    initial_line: int = Field(default=0, ge=0, le=49)
    decision_seconds: float = Field(default=0.1, ge=0.05, le=0.5)
    horizon_seconds: float = Field(default=6, ge=1, le=24)
    planning_step_seconds: float = Field(default=0.1, ge=0.05, le=1)
    iterations: int = Field(default=16, ge=4, le=2048)
    budget_ms: float = Field(default=0, ge=0, le=20)
    opponent_switch_rate: float = Field(default=0.15, ge=0, le=2)
    exploration: float = Field(default=3, gt=0, le=100)
    pass_reward: float = Field(default=2, ge=0, le=100)
    loss_penalty: float = Field(default=1, ge=0, le=1)
    collision_penalty: float = Field(default=500, ge=50, le=10000)
    switch_cost: float = Field(default=0.8, ge=0, le=2)
    normal_speed_kmh: float = Field(default=320, ge=100, le=400)
    boost_speed_kmh: float = Field(default=352, ge=100, le=400)
    normal_speed_penalty_kmh: float = Field(default=30, ge=0, le=100)
    boost_distance_m: float = Field(default=500, gt=0, le=2000)
    passing_prior: bool = False
    planning: bool = True
    side_clearance: bool = True
    synchronized: bool = False

    @model_validator(mode="after")
    def validate_options(self) -> Self:
        if self.initial_line >= self.trajectories:
            raise ValueError("Initial trajectory must be in the bank")
        if self.boost_speed_kmh < self.normal_speed_kmh:
            raise ValueError("Boost speed must be at least the normal speed")
        ratio = self.planning_step_seconds / self.decision_seconds
        if ratio < 1 or abs(ratio - round(ratio)) > 1e-8:
            raise ValueError("Planning step must be a whole multiple of the decision interval")
        return self
