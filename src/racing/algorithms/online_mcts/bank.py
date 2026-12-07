import copy
import csv
import hashlib
import os
import tempfile
from collections.abc import Callable
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, FloatArray, PassingLine
from racing.helpers.config import ROOT
from racing.helpers.policy import load, parse_canonical, serialize
from racing.helpers.racing_dataclasses import Policy
from racing.helpers.simulator import Simulator


def model_cache(data: Path, key: bytes, prefix: str = "") -> Path:
    digest = hashlib.sha256(key)
    for path in sorted(data.iterdir()):
        if path.is_file():
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    directory = ROOT / "Build/online-mcts/models"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{prefix}{digest.hexdigest()}.npz"


def calibrate(
    policy: Policy, data: Path, offsets: FloatArray, speeds: FloatArray, positions: FloatArray,
    prepared: tuple[Policy, ...],
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    cache = model_cache(
        data,
        b"position-trace-v1"
        + serialize(policy).encode()
        + offsets.tobytes()
        + speeds.tobytes()
        + (ROOT / "Binaries/libphysics.so").read_bytes()
        + "".join(serialize(line) for line in prepared).encode(),
    )
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            return (
                np.asarray(arrays["positions"], dtype=np.float64),
                np.asarray(arrays["offsets"], dtype=np.float64),
                np.asarray(arrays["speeds"], dtype=np.float64),
                np.asarray(arrays["factors"], dtype=np.float64),
            )
    model_positions = np.empty_like(positions)
    model_offsets = np.empty_like(offsets)
    model_speeds = np.empty_like(speeds)
    factors = np.empty_like(speeds)
    stations = np.arange(offsets.shape[1]) * policy.lap_length / offsets.shape[1]
    with tempfile.TemporaryDirectory(dir=cache.parent) as temporary, Simulator(data) as simulator:
        telemetry = Path(temporary) / "trace.csv"
        for line in range(len(offsets)):
            text = serialize(prepared[line])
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


def fast_passing_pair(
    policy: Policy, simulator: Simulator, reference_speeds: FloatArray, samples: FloatArray,
    evaluate: Callable[[Policy, FloatArray], PassingLine | None], *, straight: bool = False,
) -> tuple[PassingLine, ...]:
    stations = np.arange(len(policy.nodes)) * policy.lap_length / len(policy.nodes)
    distance = (stations[:, None] - samples + policy.lap_length / 2) % policy.lap_length - policy.lap_length / 2
    transition = 165 if straight else np.where(distance < 0, 290, 230)
    blend = np.max(np.clip(1 - np.abs(distance) / transition, 0, 1), axis=1)
    weights = blend**3 * (10 + blend * (-15 + 6 * blend))
    sample_indices = np.rint(samples * len(stations) / policy.lap_length).astype(np.int64) % len(stations)
    base = np.array([node.offset for node in policy.nodes])
    lower = np.array([-node.right for node in policy.nodes])
    upper = np.array([node.left for node in policy.nodes])
    sides: list[list[tuple[float, FloatArray, Policy]]] = []
    for edge in (lower + 0.8, upper - 0.8):
        choices: list[tuple[float, FloatArray, Policy]] = []
        candidate = copy.deepcopy(policy)
        for fraction, sweeps in product((0.23, 0.29, 0.35, 0.41, 0.50), (30, 70)):
            offsets = np.clip(base + weights * fraction * (edge - base), lower, upper)
            for node, offset in zip(candidate.nodes, offsets, strict=True):
                node.offset = float(offset)
            smoothed = parse_canonical(simulator.normalize(serialize(candidate), sweeps=sweeps))
            smooth_offsets = np.array([node.offset for node in smoothed.nodes])
            offsets = np.clip(offsets + weights * (smooth_offsets - offsets), lower, upper)
            for node, offset in zip(candidate.nodes, offsets, strict=True):
                node.offset = float(offset)
            text = simulator.normalize(serialize(candidate))
            speeds = np.asarray(simulator.plan())[:, 2]
            retention = float(np.min(speeds / reference_speeds))
            if retention >= 0.85:
                choices.append((retention, offsets[sample_indices], parse_canonical(text)))
        sides.append(choices)

    sample_spacing = policy.lap_length / len(stations)
    required_samples = round(80 / sample_spacing)
    if len(samples) <= required_samples:
        return ()
    distance_in_window = (samples[required_samples:] - samples[:-required_samples]) % policy.lap_length
    continuous = np.isclose(distance_in_window, required_samples * sample_spacing)
    room_window = np.ones(required_samples + 1, dtype=np.int64)

    def has_room(gap: FloatArray, clearance: float) -> bool:
        room_length = np.convolve(gap >= clearance, room_window, mode="valid")
        return bool(np.any(continuous & (room_length == len(room_window))))

    pairs = []
    for (i, left), (j, right) in product(enumerate(sides[0]), enumerate(sides[1])):
        if has_room(right[1] - left[1], 2.8):
            pairs.append((min(left[0], right[0]), left[0] + right[0], i, j))

    validated: dict[tuple[int, int], PassingLine | None] = {}
    for _, _, i, j in sorted(pairs, reverse=True):
        for side, index in ((0, i), (1, j)):
            if (side, index) not in validated:
                shape = sides[side][index][2]
                candidate = copy.deepcopy(shape)
                result = None
                for pace in (1.0, 0.98, 0.96, 0.94, 0.92):
                    for node, base_node, weight in zip(candidate.nodes, shape.nodes, weights, strict=True):
                        node.speed_scale = base_node.speed_scale * (1 - (1 - pace) * float(weight))
                    simulator.normalize(serialize(candidate))
                    if np.min(np.asarray(simulator.plan())[:, 2] / reference_speeds) < 0.85:
                        break
                    result = evaluate(candidate, samples)
                    if result is not None:
                        break
                validated[side, index] = result
        left_line, right_line = validated[0, i], validated[1, j]
        if (left_line is not None and right_line is not None
                and has_room(right_line.driven_offsets - left_line.driven_offsets, 2.6)):
            return left_line, right_line
    return ()


def passing_lines(
    policy: Policy, data: Path, reference_speeds: FloatArray, maximum_sections: int,
) -> tuple[tuple[Policy, ...], FloatArray, FloatArray]:
    cache = model_cache(
        data,
        b"fast-passing-lines-v3"
        + serialize(policy).encode()
        + reference_speeds.tobytes()
        + str(maximum_sections).encode()
        + (ROOT / "Binaries/libphysics.so").read_bytes(),
        "passing-",
    )
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            policies = tuple(parse_canonical(str(text)) for text in arrays["policies"])
            return policies, arrays["plans"], arrays["laps"]

    stations = np.arange(len(policy.nodes)) * policy.lap_length / len(policy.nodes)
    braking = reference_speeds < 310 / 3.6
    runs = np.flatnonzero(np.diff(np.r_[False, braking, False])).reshape(-1, 2)
    if len(runs) > 1 and braking[0] and braking[-1]:
        wrapped = [runs[-1, 0], runs[0, 1] + len(stations)]
        runs = np.vstack((wrapped, runs[1:-1]))
    sections = [section for section in runs if section[1] - section[0] >= 4]
    sections.sort(key=lambda section: float(np.min(reference_speeds[np.arange(*section) % len(stations)])))
    chosen: list[PassingLine] = []
    with tempfile.TemporaryDirectory(dir=cache.parent) as trace_directory, Simulator(data) as simulator:
        telemetry = Path(trace_directory) / "passing.csv"
        maximum_lap = simulator.reference_evaluate(serialize(policy)).pushlap_seconds * 1.025

        def evaluate(candidate: Policy, samples: FloatArray) -> PassingLine | None:
            text = serialize(candidate)
            result = simulator.reference_evaluate(text, telemetry)
            if not result.valid or result.pushlap_seconds > maximum_lap:
                return None
            with telemetry.open() as stream:
                rows = [row for row in csv.DictReader(stream) if row["lap"] == "1"]
            driven = np.interp(samples, [float(row["station_m"]) for row in rows],
                               [float(row["lane_m"]) for row in rows], period=policy.lap_length)
            return PassingLine(parse_canonical(text), np.array(simulator.plan()), result.pushlap_seconds, driven)

        for first, end in sorted(sections[:maximum_sections], key=lambda section: int(section[0])):
            samples = stations[np.arange(first, end) % len(stations)]
            group = fast_passing_pair(policy, simulator, reference_speeds, samples, evaluate)
            chosen.extend(group)
        fast_runs = np.flatnonzero(np.diff(np.r_[False, ~braking, False])).reshape(-1, 2)
        if len(fast_runs) > 1 and not braking[0] and not braking[-1]:
            fast_runs = np.vstack(([fast_runs[-1, 0], fast_runs[0, 1] + len(stations)], fast_runs[1:-1]))
        for first, end in fast_runs:
            if len(chosen) >= 2 * (maximum_sections + 1):
                break
            if end - first < 52:
                continue
            straight = stations[np.arange(first + 12, end + 4) % len(stations)]
            group = fast_passing_pair(policy, simulator, reference_speeds, straight, evaluate, straight=True)
            chosen.extend(group)
    if not chosen:
        raise ValueError("No passing lines survived validation")
    policies = tuple(line.policy for line in chosen)
    result_plans = np.stack([line.plan for line in chosen])
    result_laps = np.array([line.lap_seconds for line in chosen])
    temporary = cache.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, policies=[serialize(line) for line in policies],
                            plans=result_plans, laps=result_laps)
    temporary.replace(cache)
    return policies, result_plans, result_laps


@lru_cache(maxsize=2)
def build_bank(line: Path, data: Path, count: int) -> Bank:
    with Simulator(data) as simulator:
        policy = load(line, simulator)
        tuning = simulator.tuning()
        reference = simulator.reference_evaluate(serialize(policy))
        if not reference.valid:
            raise ValueError("The reference line must complete a valid stint")
        reference_plan = np.asarray(simulator.plan())
    prepared, plans, laps = passing_lines(
        policy, data, reference_plan[:, 2], (count - 3) // 2,
    )
    if len(prepared) < 3:
        raise ValueError("Fast racing needs at least three alternatives to the reference line")
    prepared = (policy, *prepared)
    plans = np.concatenate((reference_plan[None], plans))
    offsets = np.array([[node.offset for node in line.nodes] for line in prepared])
    positions, speeds = plans[:, :, :2].copy(), plans[:, :, 2].copy()
    validated_laps = np.r_[reference.pushlap_seconds, laps]
    model_positions, model_offsets, model_speeds, factors = calibrate(
        policy, data, offsets, speeds, positions, prepared,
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
    for array in (
        offsets,
        positions,
        speeds,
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
        curvature,
        centre,
        segments,
        tuning,
        validated_laps,
        model_positions,
        model_offsets,
        model_speeds,
        factors,
        errors,
    )
