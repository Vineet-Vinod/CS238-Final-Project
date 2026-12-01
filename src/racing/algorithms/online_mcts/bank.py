import copy
import csv
import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from racing.algorithms.discrete_trajectories.bank import native_trajectories
from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, FloatArray
from racing.helpers.config import ROOT
from racing.helpers.policy import load, serialize
from racing.helpers.racing_dataclasses import Policy
from racing.helpers.simulator import Simulator


def calibrate(
    policy: Policy, data: Path, offsets: FloatArray, speeds: FloatArray, positions: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    digest = hashlib.sha256(
        b"position-trace-v1"
        + serialize(policy).encode()
        + offsets.tobytes()
        + speeds.tobytes()
        + (ROOT / "Binaries/libphysics.so").read_bytes()
    )
    for path in sorted(data.iterdir()):
        if path.is_file():
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    directory = ROOT / "Build/online-mcts/models"
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / f"{digest.hexdigest()}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            return (
                np.asarray(arrays["positions"], dtype=np.float64),
                np.asarray(arrays["offsets"], dtype=np.float64),
                np.asarray(arrays["speeds"], dtype=np.float64),
                np.asarray(arrays["factors"], dtype=np.float64),
            )
    before = positions[0] - np.roll(positions[0], 1, axis=0)
    after = np.roll(positions[0], -1, axis=0) - positions[0]
    denominator = (
        np.linalg.norm(before, axis=1)
        * np.linalg.norm(after, axis=1)
        * np.linalg.norm(before + after, axis=1)
    )
    curve = 2 * (before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]) / np.maximum(0.001, denominator)
    curve = np.abs(np.mean(np.stack([np.roll(curve, shift) for shift in range(-8, 9)]), axis=0))
    model_positions = np.empty_like(positions)
    model_offsets = np.empty_like(offsets)
    model_speeds = np.empty_like(speeds)
    factors = np.empty_like(speeds)
    stations = np.arange(offsets.shape[1]) * policy.lap_length / offsets.shape[1]
    candidate = copy.deepcopy(policy)
    with tempfile.TemporaryDirectory(dir=directory) as temporary, Simulator(data) as simulator:
        telemetry = Path(temporary) / "trace.csv"
        for line in range(len(offsets)):
            for scale in (1.0, 0.98, 0.96, 0.94):
                for node, original, offset, curvature in zip(
                    candidate.nodes, policy.nodes, offsets[line], curve, strict=True
                ):
                    node.offset = float(offset)
                    correction = min(1.0, float(curvature) / 0.001) * min(
                        1.0, abs(float(offset) - original.offset) / 0.5
                    )
                    node.speed_scale = original.speed_scale * (1 - (1 - scale) * correction)
                text = serialize(candidate)
                simulator.normalize(text)
                if np.allclose(np.array(simulator.plan())[:, 2], speeds[line], rtol=1e-6, atol=1e-5):
                    break
            else:
                raise ValueError("Cannot reconstruct validated trajectory for calibration")
            result = simulator.reference_evaluate(text, telemetry)
            if not result.valid:
                raise ValueError("Calibration requires a valid native fixed-line stint")
            with telemetry.open() as stream:
                rows = [row for row in csv.DictReader(stream) if row["lap"] == "1"]
            time = np.array([float(row["time_s"]) for row in rows])
            progress = np.array([float(row["station_m"]) for row in rows])
            velocity = np.array([float(row["speed_kph"]) / 3.6 for row in rows])
            rate = np.gradient(
                np.unwrap(progress * 2 * np.pi / policy.lap_length) * policy.lap_length / (2 * np.pi), time
            )
            for axis, key in enumerate(("x_m", "y_m")):
                model_positions[line, :, axis] = np.interp(
                    stations, progress, [float(row[key]) for row in rows], period=policy.lap_length
                )
            model_offsets[line] = np.interp(
                stations, progress, [float(row["lane_m"]) for row in rows], period=policy.lap_length
            )
            model_speeds[line] = np.interp(stations, progress, velocity, period=policy.lap_length)
            ratios = np.clip(rate / np.maximum(1, velocity), 0.5, 1.5)
            factors[line] = np.interp(stations, progress, ratios, period=policy.lap_length)
    temporary_cache = cache.with_suffix(f".{os.getpid()}.tmp")
    with temporary_cache.open("wb") as stream:
        np.savez_compressed(
            stream, positions=model_positions, offsets=model_offsets, speeds=model_speeds, factors=factors
        )
    temporary_cache.replace(cache)
    return model_positions, model_offsets, model_speeds, factors


@lru_cache(maxsize=2)
def build_bank(line: Path, data: Path, count: int = 50) -> Bank:
    with Simulator(data) as simulator:
        policy = load(line, simulator)
        tuning = simulator.tuning()
    offsets, positions, speeds, validated_laps, separation = native_trajectories(policy, data, count)
    model_positions, model_offsets, model_speeds, factors = calibrate(
        policy, data, offsets, speeds, positions
    )
    errors = np.linalg.norm(model_positions - positions, axis=2)
    errors = np.maximum.reduce([np.roll(errors, shift, axis=1) for shift in (-1, 0, 1)])
    before = positions - np.roll(positions, 1, axis=1)
    after = np.roll(positions, -1, axis=1) - positions
    denominator = (
        np.linalg.norm(before, axis=2)
        * np.linalg.norm(after, axis=2)
        * np.linalg.norm(before + after, axis=2)
    )
    curvature = (
        2
        * np.abs(before[:, :, 0] * after[:, :, 1] - before[:, :, 1] * after[:, :, 0])
        / np.maximum(0.001, denominator)
    )
    centre = np.array([(node.x, node.y) for node in policy.nodes])
    segments = np.roll(centre, -1, axis=0) - centre
    profiles = np.minimum(speeds[None, :, :], np.array([320, 352])[:, None, None] / 3.6)
    profiles[0] = np.maximum(0, profiles[0] - 30 / 3.6)
    for array in (
        offsets,
        positions,
        speeds,
        profiles,
        curvature,
        centre,
        segments,
        validated_laps,
        model_positions,
        model_offsets,
        model_speeds,
        factors,
        errors,
    ):
        array.flags.writeable = False
    return Bank(
        policy,
        positions,
        offsets,
        speeds,
        profiles,
        curvature,
        centre,
        segments,
        tuning,
        validated_laps,
        separation,
        model_positions,
        model_offsets,
        model_speeds,
        factors,
        errors,
    )


if __name__ == "__main__":
    from racing.helpers.config import ROOT

    bank = build_bank(ROOT / "Content/Data/silverstone.ffline", ROOT / "Content/Data")
    print(
        f"Validated {len(bank.offsets)} lines; native laps {bank.validated_laps.min():.3f}–{bank.validated_laps.max():.3f} s"
    )
