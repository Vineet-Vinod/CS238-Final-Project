import copy
import hashlib
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from racing.algorithms.discrete_trajectories.discrete_trajectories_dataclasses import (
    FloatArray,
    IntArray,
    TrajectoryBank,
)
from racing.helpers.config import ROOT
from racing.helpers.policy import load, serialize
from racing.helpers.racing_dataclasses import Policy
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


def native_trajectories(
    policy: Policy, data: Path, count: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
    digest = hashlib.sha256(serialize(policy).encode() + str(count).encode())
    dependencies = [
        Path(__file__),
        ROOT / "Binaries/libphysics.so",
        *sorted(path for path in data.iterdir() if path.is_file()),
    ]
    for path in dependencies:
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    cache = ROOT / "Build/discrete-racing/banks" / f"{digest.hexdigest()}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            return (
                np.asarray(arrays["offsets"], dtype=np.float64),
                np.asarray(arrays["positions"], dtype=np.float64),
                np.asarray(arrays["speeds"], dtype=np.float64),
                np.asarray(arrays["validated_laps"], dtype=np.float64),
                float(arrays["minimum"]),
            )
    base = np.array([node.offset for node in policy.nodes], dtype=np.float64)
    left = np.array([node.left for node in policy.nodes], dtype=np.float64)
    right = np.array([node.right for node in policy.nodes], dtype=np.float64)
    samples = len(base)
    candidate = copy.deepcopy(policy)
    accepted = [base]
    minimum = math.inf
    with Simulator(data) as simulator:
        reference = simulator.reference_evaluate(serialize(policy))
        if not reference.valid:
            raise ValueError("The saved reference policy must complete a valid stint")
        plans = [np.array(simulator.plan(), dtype=np.float64)]
        validated_laps = [reference.pushlap_seconds]
        first = plans[0][:, :2] - np.roll(plans[0][:, :2], 1, axis=0)
        second = np.roll(plans[0][:, :2], -1, axis=0) - plans[0][:, :2]
        divisor = (
            np.linalg.norm(first, axis=1)
            * np.linalg.norm(second, axis=1)
            * np.linalg.norm(first + second, axis=1)
        )
        curve = 2 * (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / np.maximum(0.001, divisor)
        curve = np.abs(np.mean(np.stack([np.roll(curve, shift) for shift in range(-8, 9)]), axis=0))
        stations = np.arange(samples) * policy.lap_length / samples
        for attempt in range(1, 12001):
            if attempt <= 8:
                centre = policy.lap_length * (0.25, 0.75, 0.45, 0.90)[(attempt - 1) // 2]
                width = 400.0
                amplitude = 5.0 * (-1 if attempt % 2 else 1)
            else:
                centre = policy.lap_length * radical_inverse(attempt, 2)
                width = 250 + 350 * radical_inverse(attempt, 3)
                amplitude = (2 + 3 * radical_inverse(attempt, 5)) * (-1 if attempt % 2 else 1)
            distance = (stations - centre + policy.lap_length / 2) % policy.lap_length - policy.lap_length / 2
            offset = np.clip(base + amplitude * np.exp(-0.5 * (distance / width) ** 4), -right, left)
            separation = float(np.min(np.sqrt(np.mean((np.array(accepted) - offset) ** 2, axis=1))))
            if separation < 0.30:
                continue
            for scale in (1.0, 0.98, 0.96, 0.94):
                for node, original, value, curvature in zip(
                    candidate.nodes, policy.nodes, offset, curve, strict=True
                ):
                    node.offset = float(value)
                    correction = min(1.0, float(curvature) / 0.001) * min(
                        1.0, abs(float(value) - original.offset) / 0.5
                    )
                    node.speed_scale = original.speed_scale * (1 - (1 - scale) * correction)
                result = simulator.reference_evaluate(serialize(candidate))
                if result.valid and result.pushlap_seconds <= reference.pushlap_seconds * 1.10:
                    break
            else:
                continue
            minimum = min(minimum, separation)
            accepted.append(offset)
            plans.append(np.array(simulator.plan(), dtype=np.float64))
            validated_laps.append(result.pushlap_seconds)
            if len(accepted) == count:
                break
    if len(accepted) != count:
        raise RuntimeError("Could not generate enough distinct fast trajectories with valid stints")
    offsets = np.array(accepted, dtype=np.float64)
    native_plans = np.array(plans, dtype=np.float64)
    positions = native_plans[:, :, :2].copy()
    speeds = native_plans[:, :, 2].copy()
    checked_laps = np.array(validated_laps, dtype=np.float64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            offsets=offsets,
            positions=positions,
            speeds=speeds,
            validated_laps=checked_laps,
            minimum=minimum,
        )
    temporary.replace(cache)
    return offsets, positions, speeds, checked_laps, minimum


@lru_cache(maxsize=2)
def build_bank(
    line: Path, data: Path, count: int, tolerance: float, maximum_iterations: int
) -> TrajectoryBank:
    with Simulator(data) as simulator:
        policy = load(line, simulator)
        raw_tuning = simulator.tuning()
    if not 64 <= len(policy.nodes) <= 1024:
        raise ValueError("The discrete planner requires a line with 64..1024 samples")
    offsets, positions, speeds, checked_laps, minimum = native_trajectories(policy, data, count)
    before = positions - np.roll(positions, 1, axis=1)
    after = np.roll(positions, -1, axis=1) - positions
    distance = np.linalg.norm(after, axis=2)
    denominator = np.linalg.norm(before, axis=2) * distance * np.linalg.norm(before + after, axis=2)
    curvature = 2 * np.abs(before[:, :, 0] * after[:, :, 1] - before[:, :, 1] * after[:, :, 0])
    curvature /= np.maximum(0.001, denominator)
    laps = np.sum(2 * distance / (speeds + np.roll(speeds, -1, axis=1)), axis=1)
    if float(np.max(laps)) > float(np.min(laps)) * 1.30:
        raise RuntimeError("Generated trajectories exceed the 30% profile lap-time spread")
    values, candidates, iterations, residual = solve(
        offsets, speeds, policy.lap_length, tolerance, maximum_iterations
    )
    for array in (positions, offsets, speeds, curvature, values, candidates, laps, checked_laps):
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
        checked_laps,
    )
