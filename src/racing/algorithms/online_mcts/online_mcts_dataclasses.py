from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from racing.helpers.racing_dataclasses import Policy

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class Bank:
    policy: Policy
    positions: FloatArray
    offsets: FloatArray
    speeds: FloatArray
    profiles: FloatArray
    curvature: FloatArray
    centre: FloatArray
    segments: FloatArray
    tuning: dict[str, float | list[float]]
    validated_laps: FloatArray
    minimum_separation: float
    model_positions: FloatArray
    model_offsets: FloatArray
    model_speeds: FloatArray
    station_factors: FloatArray
    tracking_errors: FloatArray
    _projections: dict[tuple[float, float], tuple[float, float]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _segment_lengths_squared: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        lengths = np.sum(self.segments**2, axis=1)
        lengths.setflags(write=False)
        object.__setattr__(self, "_segment_lengths_squared", lengths)

    def sample(self, line: int, station: float) -> tuple[float, float, float]:
        coordinate = station % self.policy.lap_length * self.offsets.shape[1] / self.policy.lap_length
        first = int(coordinate)
        second = (first + 1) % self.offsets.shape[1]
        weight = coordinate - first
        point = self.positions[line, first] * (1 - weight) + self.positions[line, second] * weight
        speed = self.speeds[line, first] * (1 - weight) + self.speeds[line, second] * weight
        return float(point[0]), float(point[1]), float(speed)

    def lane(self, line: int, station: float) -> float:
        coordinate = station % self.policy.lap_length * self.offsets.shape[1] / self.policy.lap_length
        first = int(coordinate)
        weight = coordinate - first
        return float(
            self.offsets[line, first] * (1 - weight)
            + self.offsets[line, (first + 1) % self.offsets.shape[1]] * weight
        )

    def project(self, x: float, y: float) -> tuple[float, float]:
        key = x, y
        cached = self._projections.get(key)
        if cached is not None:
            return cached
        displacement = np.array([x, y]) - self.centre
        lengths_squared = self._segment_lengths_squared
        fractions = np.clip(np.sum(displacement * self.segments, axis=1) / lengths_squared, 0, 1)
        residual = displacement - self.segments * fractions[:, None]
        index = int(np.argmin(np.sum(residual**2, axis=1)))
        station = (index + float(fractions[index])) * self.policy.lap_length / len(self.centre)
        tangent = self.segments[index] / np.sqrt(lengths_squared[index])
        lane = -residual[index, 0] * tangent[1] + residual[index, 1] * tangent[0]
        result = station, float(lane)
        if len(self._projections) >= 512:
            self._projections.clear()
        self._projections[key] = result
        return result


@dataclass
class OpponentBelief:
    probabilities: FloatArray
    station: float
    speed: float
    lane: float
    lateral_speed: float
    observed_at: float
    x: float
    y: float
    vx: float = 0
    vy: float = 0


@dataclass(frozen=True)
class Decision:
    action: int
    iterations: int
    nodes: int
    depth: int
    seconds: float
    values: FloatArray
    visits: IntArray
    legal: IntArray
    eligible: bool
    baseline_value: float
    tree_action: int
    comparison_samples: int
    policy_values: FloatArray
    passing_actions: IntArray


@dataclass(frozen=True)
class PolicyComparison:
    incumbent_action: int
    baseline_value: float
    candidate_value: float


@dataclass
class Statistics:
    decisions: int = 0
    iterations: int = 0
    switches: int = 0
    boost_decisions: int = 0
    shield_seconds: float = 0.0
    recovery_seconds: float = 0.0
    maximum_seconds: float = 0.0
    maximum_nodes: int = 0
    maximum_depth: int = 0


@dataclass(frozen=True)
class StudyFrame:
    station: float
    speed: float
    active: bool
    target: int
    collision_limit: float
    profile: float


@dataclass(frozen=True)
class GridSlot:
    station: float
    lane: float


@dataclass(frozen=True)
class RaceIncident:
    time_s: float
    car: str
    reason: str
    completed_laps: int
    station_m: float
    speed_mps: float
    x_m: float
    y_m: float
    heading: float
    lap_seconds: float


@dataclass
class SideSpace:
    side: int
    lane: float
    rate: float
    observed_at: float
    last_overlap: float


@dataclass(frozen=True)
class ClearanceReplayResult:
    enabled: bool
    time_offset: float
    heading_offset: float
    contact_time: float | None
    minimum_distance: float
    maximum_correction: float
    on_track: bool
    control_p99_ms: float
    control_max_ms: float
    reference_pose_error_m: float
