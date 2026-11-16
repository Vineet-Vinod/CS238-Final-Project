import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from racing.algorithms.discrete_trajectories.discrete_trajectories_dataclasses import (
    FloatArray,
    IntArray,
    TrajectoryBank,
)
from racing.helpers.policy import load
from racing.helpers.simulator import Simulator

STRIDE = 16
DISCOUNT_SECONDS = 12.0
# Model parameters from the frozen Silverstone tuning.
LATERAL_ACCELERATION = 1.78 * 9.80665 * 1.05 * 0.97
DOWNFORCE_GAIN = 1.65


def radical_inverse(value: int, base: int) -> float:
    result = 0.0
    factor = 1.0 / base
    while value:
        result += (value % base) * factor
        value //= base
        factor /= base
    return result


def solve(
    offsets: FloatArray, speeds: FloatArray, lap_length: float, tolerance: float, maximum_iterations: int
) -> tuple[FloatArray, IntArray, int, float]:
    count, samples = offsets.shape
    actions = min(9, count)
    candidates = np.empty((count, samples, actions), dtype=np.int64)
    quantiles = np.linspace(0, count - 1, actions, dtype=np.int64)
    for sample in range(samples):
        difference = np.abs(offsets[:, sample, None] - offsets[None, :, sample])
        candidates[:, sample] = np.argsort(difference, axis=1, kind="stable")[:, quantiles]
        candidates[:, sample, 0] = np.arange(count)
    stations = np.arange(samples, dtype=np.int64)[None, :, None]
    future = (stations + STRIDE) % samples
    target_speed = speeds[candidates, stations]
    distance = lap_length * STRIDE / samples
    duration = distance / np.maximum(8.0, np.minimum(speeds[:, :, None], target_speed))
    difference = offsets[candidates, stations] - offsets[:, :, None]
    switched = candidates != np.arange(count)[:, None, None]
    reward = distance * 0.04 - duration * 0.2 - switched * (0.03 + 0.01 * difference**2)
    discount = np.exp(-duration / DISCOUNT_SECONDS)
    values = np.zeros_like(offsets)
    for iteration in range(1, maximum_iterations + 1):
        updated = np.max(reward + discount * values[candidates, future], axis=2)
        residual = float(np.max(np.abs(updated - values)))
        values = updated
        if residual <= tolerance:
            return values, candidates, iteration, residual
    raise RuntimeError(f"Value iteration did not converge: residual {residual:g} > {tolerance:g}")


@lru_cache(maxsize=2)
def build_bank(
    line: Path, data: Path, count: int, tolerance: float, maximum_iterations: int
) -> TrajectoryBank:
    with Simulator(data) as simulator:
        policy = load(line, simulator)
        raw_tuning = simulator.tuning()
    if not 64 <= len(policy.nodes) <= 1024:
        raise ValueError("The discrete planner requires a line with 64..1024 samples")
    tuning = {key: value for key, value in raw_tuning.items() if isinstance(value, float)}
    base = np.array([node.offset for node in policy.nodes], dtype=np.float64)
    left = np.array([node.left for node in policy.nodes], dtype=np.float64)
    right = np.array([node.right for node in policy.nodes], dtype=np.float64)
    samples = len(base)
    angle = np.arange(samples) * 2 * math.pi / samples
    accepted = [base]
    minimum = math.inf
    for attempt in range(1, 12001):
        bias = 2 * radical_inverse(attempt, 2) - 1
        phase = 2 * math.pi * radical_inverse(attempt, 3)
        phase2 = 2 * math.pi * radical_inverse(attempt, 5)
        preferred = 0.5 * bias + 0.32 * np.sin(3 * angle + phase) + 0.18 * np.sin(7 * angle + phase2)
        offset = np.clip(
            0.4 * base + 0.6 * np.where(preferred >= 0, left, right) * preferred, -right + 0.15, left - 0.15
        )
        separation = float(np.min(np.sqrt(np.mean((np.array(accepted) - offset) ** 2, axis=1))))
        if separation < 0.30:
            continue
        minimum = min(minimum, separation)
        accepted.append(offset)
        if len(accepted) == count:
            break
    if len(accepted) != count:
        raise RuntimeError("Could not generate enough distinct trajectories")
    offsets = np.array(accepted, dtype=np.float64)
    centre = np.array([(node.x, node.y) for node in policy.nodes], dtype=np.float64)
    normal = np.array([(-node.tangent_y, node.tangent_x) for node in policy.nodes], dtype=np.float64)
    positions = centre[None, :, :] + normal[None, :, :] * offsets[:, :, None]
    before = positions - np.roll(positions, 1, axis=1)
    after = np.roll(positions, -1, axis=1) - positions
    distance = np.linalg.norm(after, axis=2)
    denominator = np.linalg.norm(before, axis=2) * distance * np.linalg.norm(before + after, axis=2)
    curvature = 2 * np.abs(before[:, :, 0] * after[:, :, 1] - before[:, :, 1] * after[:, :, 0])
    curvature /= np.maximum(0.001, denominator)
    reference = tuning["maxForwardSpeed"] / 17.0
    grip = LATERAL_ACCELERATION * 0.72
    grip_array = grip * np.array([node.surface_grip for node in policy.nodes])[None, :]
    divisor = curvature - grip_array * DOWNFORCE_GAIN / reference**2
    speeds = np.minimum(reference + 30 / 3.6, np.sqrt(grip_array / np.maximum(0.000001, divisor)))
    braking = tuning["brakeDeceleration"] / 17.0 * tuning["brakeLowSpeedScale"] * 0.6
    acceleration = tuning["engineAcceleration"] / 17.0 * 0.55
    for _ in range(4):
        for sample in range(samples - 1, -1, -1):
            speeds[:, sample] = np.minimum(
                speeds[:, sample],
                np.sqrt(speeds[:, (sample + 1) % samples] ** 2 + 2 * braking * distance[:, sample]),
            )
        for sample in range(samples):
            speeds[:, sample] = np.minimum(
                speeds[:, sample],
                np.sqrt(speeds[:, sample - 1] ** 2 + 2 * acceleration * distance[:, sample - 1]),
            )
    laps = np.sum(2 * distance / (speeds + np.roll(speeds, -1, axis=1)), axis=1)
    if float(np.max(laps)) > float(np.min(laps)) * 1.30:
        raise RuntimeError("Generated trajectories exceed the 30% profile lap-time spread")
    values, candidates, iterations, residual = solve(
        offsets, speeds, policy.lap_length, tolerance, maximum_iterations
    )
    for array in (positions, offsets, speeds, curvature, values, candidates, laps):
        array.flags.writeable = False
    return TrajectoryBank(
        policy,
        positions,
        offsets,
        speeds,
        curvature,
        values,
        candidates,
        raw_tuning,
        iterations,
        residual,
        minimum,
        laps,
    )
