from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from racing.helpers.racing_dataclasses import Policy

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Bank:
    policy: Policy
    positions: FloatArray
    offsets: FloatArray
    speeds: FloatArray
    curvature: FloatArray
    centre: FloatArray
    segments: FloatArray
    tuning: dict[str, float | list[float]]
    validated_laps: FloatArray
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


@dataclass(frozen=True)
class PassingLine:
    policy: Policy
    plan: FloatArray
    lap_seconds: float
    driven_offsets: FloatArray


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
    acceleration: float = 0
    observed_lane_rate: float = 0


@dataclass(frozen=True)
class Decision:
    action: int
    seconds: float
    attack_distance: float


@dataclass
class SideSpace:
    side: int
    lane: float
    rate: float
    observed_at: float
    last_overlap: float
    track_gap: float = 0
    track_closing: float = 0
