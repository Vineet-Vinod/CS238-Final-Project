from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from racing.helpers.racing_dataclasses import Policy

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class TrajectoryBank:
    policy: Policy
    positions: FloatArray
    offsets: FloatArray
    speeds: FloatArray
    curvature: FloatArray
    values: FloatArray
    candidates: IntArray
    tuning: dict[str, float | list[float]]
    iterations: int
    residual: float
    minimum_separation: float
    profile_laps: FloatArray
    validated_laps: FloatArray

    def sample(self, line: int, station: float) -> tuple[float, float, float]:
        coordinate = station % self.policy.lap_length / self.policy.lap_length * self.offsets.shape[1]
        first = int(coordinate)
        second = (first + 1) % self.offsets.shape[1]
        t = coordinate - first
        a = self.positions[line, first]
        b = self.positions[line, second]
        speed = self.speeds[line, first] * (1 - t) + self.speeds[line, second] * t
        return float(a[0] + (b[0] - a[0]) * t), float(a[1] + (b[1] - a[1]) * t), float(speed)


@dataclass
class Belief:
    probabilities: FloatArray
    station: float
    speed: float
    lane: float
    variance: float = 0.64
    age: float = 0.0
    lateral_speed: float = 0.0

    def sample_lines(self) -> IntArray:
        return np.minimum(
            len(self.probabilities) - 1,
            np.searchsorted(np.cumsum(self.probabilities), (np.arange(8) + 0.5) / 8),
        ).astype(np.int64)


@dataclass(frozen=True)
class OpponentForecast:
    stations: FloatArray
    speeds: FloatArray


@dataclass
class DecisionStats:
    decisions: int = 0
    switches: int = 0
    space_events: int = 0
    yields: int = 0
    yield_seconds: float = 0.0
    boosts: int = 0
    boost_seconds: float = 0.0
    recovery_seconds: float = 0.0
    maximum_seconds: float = 0.0
    total_seconds: float = 0.0
    maximum_cpu_seconds: float = 0.0


@dataclass(frozen=True)
class PassEvent:
    time_seconds: float
    overtaker: str
    passed: str
    station_metres: float
    order_gap_metres: float
    lateral_gap_metres: float
    corner: bool
