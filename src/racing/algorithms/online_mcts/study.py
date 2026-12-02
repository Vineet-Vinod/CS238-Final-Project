"""Matched-seed horizon/reward study and static passing-corridor diagnostics."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.experiment import RunOptions, run
from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, StudyFrame
from racing.algorithms.online_mcts.options import Options
from racing.helpers.config import ROOT

VARIANTS = {
    "baseline": Options(),
    "passing": Options(passing_prior=True),
    "combined-passing": Options(
        horizon_seconds=12, planning_step_seconds=0.5, loss_penalty=0.75, passing_prior=True
    ),
    "coarse": Options(planning_step_seconds=0.5),
    "horizon": Options(horizon_seconds=12, planning_step_seconds=0.5),
    "yield": Options(loss_penalty=0.75),
    "combined": Options(horizon_seconds=12, planning_step_seconds=0.5, loss_penalty=0.75),
}


def corridors(
    bank: Bank, leader: int, sample: int, candidates: list[int] | None = None, clearance_m: float = 2.9
) -> tuple[int, float]:
    count = bank.offsets.shape[1]
    length = 100
    indices = (sample + np.arange(round(length * count / bank.policy.lap_length) + 1)) % count
    separation = bank.model_offsets[:, indices] - bank.model_offsets[leader, indices]
    clear = np.all(separation >= clearance_m, axis=1) | np.all(separation <= -clearance_m, axis=1)
    speeds = np.minimum(bank.speeds[:, indices], 352 / 3.6)
    times = np.mean(1 / speeds, axis=1) * length
    penalties = times - times[leader]
    if candidates is not None:
        clear &= np.isin(np.arange(len(clear)), candidates)
    useful = clear & (penalties <= 0.5)
    return int(np.sum(useful)), float(np.min(penalties[clear])) if np.any(clear) else float("nan")


def analyze(directory: Path, bank: Bank) -> dict[str, float]:
    frames: dict[str, dict[int, StudyFrame]] = {}
    with (directory / "race.csv").open() as stream:
        for row in csv.DictReader(stream):
            frames.setdefault(row["time_s"], {})[int(row["car"])] = StudyFrame(
                station=float(row["station_m"]),
                speed=float(row["speed_mps"]),
                active=bool(int(row["active"])),
                target=int(row["target"]),
                collision_limit=float(row["collision_limit_mps"]),
                profile=float(row["profile_mps"]),
            )
    metrics = {
        name: 0.0
        for name in [
            "alongside_s",
            "close_s",
            "catching_s",
            "separated_s",
            "close_traffic_limited_s",
            "close_braking_shield_s",
            "close_open_corridor_s",
            "close_no_corridor_s",
            "close_reference_leader_s",
            "approaches",
            "active_pair_s",
            "gap_integral_m_s",
        ]
    }
    prior_time = 0.0
    prior_close = False
    cache: dict[tuple[int, int], tuple[int, float]] = {}
    for stamp, cars in frames.items():
        now = float(stamp)
        dt, prior_time = now - prior_time, now
        if len(cars) != 2 or any(not row.active for row in cars.values()):
            continue
        first, second = cars[0], cars[1]
        delta = (
            first.station - second.station + bank.policy.lap_length / 2
        ) % bank.policy.lap_length - bank.policy.lap_length / 2
        gap = abs(delta)
        leader, follower = (first, second) if delta >= 0 else (second, first)
        category = (
            "alongside_s"
            if gap <= 8
            else "close_s"
            if gap <= 40
            else "catching_s"
            if gap <= 500
            else "separated_s"
        )
        metrics[category] += dt
        metrics["active_pair_s"] += dt
        metrics["gap_integral_m_s"] += gap * dt
        close = gap <= 40
        if close and not prior_close:
            metrics["approaches"] += 1
        prior_close = close
        if close:
            if follower.collision_limit < min(follower.profile, 352 / 3.6) - 1:
                metrics["close_traffic_limited_s"] += dt
            if follower.speed > follower.collision_limit + 0.5:
                metrics["close_braking_shield_s"] += dt
            line = int(leader.target)
            sample = int(
                follower.station % bank.policy.lap_length * bank.offsets.shape[1] / bank.policy.lap_length
            )
            key = line, sample
            if key not in cache:
                cache[key] = corridors(bank, line, sample)
            metrics["close_open_corridor_s" if cache[key][0] > 0 else "close_no_corridor_s"] += dt
            if line == 0:
                metrics["close_reference_leader_s"] += dt
    stamps = np.array([float(stamp) for stamp in frames])
    paired = list(frames.values())
    candidate_counts = {
        name: 0.0
        for name in [
            "coverage_logged",
            "close_choice_decisions",
            "close_choice_legal_sum",
            "close_choice_visited_sum",
            "close_choice_evaluated_sum",
            "close_choice_corridor_visited",
            "close_choice_corridor_evaluated",
            "close_choice_corridor_available",
            "close_choice_corridor_legal",
            "close_choice_corridor_selected",
            "close_choices_with_priority",
            "close_priority_all_visited",
            "close_priority_all_compared",
            "close_priority_selected",
        ]
    }
    with (directory / "decisions.csv").open() as stream:
        for row in csv.DictReader(stream):
            if "legal_count" in row:
                candidate_counts["coverage_logged"] = 1
            if "legal_count" not in row or int(row["legal_count"]) <= 1:
                continue
            index = min(int(np.searchsorted(stamps, float(row["time_s"]))), len(paired) - 1)
            cars = paired[index]
            if len(cars) != 2 or any(not car.active for car in cars.values()):
                continue
            own = int(row["car"].split("-")[-1]) - 1
            ego, other = cars[own], cars[1 - own]
            gap = (
                other.station - ego.station + bank.policy.lap_length / 2
            ) % bank.policy.lap_length - bank.policy.lap_length / 2
            if not 8 < gap <= 40:
                continue
            sample = int(
                ego.station % bank.policy.lap_length * bank.offsets.shape[1] / bank.policy.lap_length
            )
            legal = [int(line) for line in row["legal_lines"].split()]
            visited = [int(line) for line in row["visited_lines"].split()]
            evaluated = [int(line) for line in row["evaluated_lines"].split()]
            preferred = [int(line) for line in row.get("passing_prior_lines", "").split()]
            if preferred:
                candidate_counts["close_choices_with_priority"] += 1
                candidate_counts["close_priority_all_visited"] += float(set(preferred) <= set(visited))
                candidate_counts["close_priority_all_compared"] += float(set(preferred) <= set(evaluated))
                candidate_counts["close_priority_selected"] += float(int(row["target"]) in preferred)

            candidate_counts["close_choice_decisions"] += 1
            candidate_counts["close_choice_legal_sum"] += int(row["legal_count"])
            candidate_counts["close_choice_visited_sum"] += len(visited)
            candidate_counts["close_choice_evaluated_sum"] += len(evaluated)
            candidate_counts["close_choice_corridor_visited"] += float(
                corridors(bank, int(other.target), sample, visited)[0] > 0
            )
            candidate_counts["close_choice_corridor_evaluated"] += float(
                corridors(bank, int(other.target), sample, evaluated)[0] > 0
            )
            candidate_counts["close_choice_corridor_available"] += float(
                corridors(bank, int(other.target), sample)[0] > 0
            )
            candidate_counts["close_choice_corridor_legal"] += float(
                corridors(bank, int(other.target), sample, legal)[0] > 0
            )
            candidate_counts["close_choice_corridor_selected"] += float(
                corridors(bank, int(other.target), sample, [int(row["target"])])[0] > 0
            )
    metrics.update(candidate_counts)
    metrics["mean_gap_m"] = metrics.pop("gap_integral_m_s") / max(1e-9, metrics["active_pair_s"])
    return metrics


def lane_report(bank: Bank) -> dict[str, object]:
    counts, penalties = zip(
        *(corridors(bank, 0, sample) for sample in range(bank.offsets.shape[1])), strict=True
    )
    available = np.array(counts)
    penalty = np.array(penalties)
    widths = np.ptp(bank.model_offsets, axis=0)
    turning = bank.model_speeds[0] * bank.curvature[0] > 0.1
    return {
        "definition": "Static modeled lanes separated by at least 2.9 m on the same side for the next 100 m, with at most 0.5 s extra target-profile travel time. Not a dynamic collision/transition guarantee.",
        "reference_open_fraction": float(np.mean(available > 0)),
        "clearance_sensitivity": {
            str(clearance): sum(
                corridors(bank, 0, sample, clearance_m=clearance)[0] > 0
                for sample in range(bank.offsets.shape[1])
            )
            / bank.offsets.shape[1]
            for clearance in (2.2, 2.9, 3.7)
        },
        "turning_definition": "Reference model speed times path curvature > 0.1 rad/s",
        "reference_open_fraction_turning": float(np.mean(available[turning] > 0)),
        "reference_open_fraction_straight": float(np.mean(available[~turning] > 0)),
        "reference_median_useful_lines": float(np.median(available)),
        "model_lane_width_min_m": float(widths.min()),
        "model_lane_width_median_m": float(np.median(widths)),
        "mean_best_corridor_penalty_s_per_100m": float(np.nanmean(penalty)),
        "station_m": (np.arange(len(available)) * bank.policy.lap_length / len(available)).tolist(),
        "useful_lines": available.tolist(),
        "native_lap_times_s": bank.validated_laps.tolist(),
    }


def check_storage() -> None:
    worktrees = [
        ROOT.parent / name
        for name in ["discrete-racing", "online-mcts", "mcts-horizon", "continuous-mpc", "mcts-passing-prior"]
    ]
    existing = [str(path) for path in worktrees if path.exists()]
    usage = subprocess.check_output(["du", "-s", "-B1", *existing], text=True)
    additional = sum(int(row.split()[0]) for row in usage.splitlines()) - 462266368
    if additional >= 4_800_000_000:
        raise RuntimeError("Study stopped with 200 MB reserved below the 5 GB experiment storage limit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=["baseline", "coarse", "horizon", "yield", "combined"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 41])
    parser.add_argument("--output", type=Path, default=ROOT / "Build/online-mcts/horizon-study")
    args = parser.parse_args()
    output_root: Path = args.output
    output_root.resolve().relative_to(ROOT / "Build")
    library_hash = hashlib.sha256((ROOT / "Binaries/libmcts.so").read_bytes()).hexdigest()
    bank = build_bank(ROOT / "Content/Data/silverstone.ffline", ROOT / "Content/Data")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "lanes.json").write_text(json.dumps(lane_report(bank), indent=2) + "\n")
    for variant in args.variants:
        for seed in args.seeds:
            output = output_root / f"{variant}-{seed}"
            check_storage()
            requested = RunOptions(seed=seed, output=output, planner=VARIANTS[variant])
            if (output / "summary.json").exists():
                previous = RunOptions.model_validate_json((output / "experiment.json").read_text())
                saved: dict[str, object] = json.loads((output / "summary.json").read_text())
                if previous != requested or saved["planner_library_sha256"] != library_hash:
                    raise ValueError(f"Existing run has different options or planner build: {output}")
            else:
                run(requested)
            metrics = analyze(output, bank)
            (output / "phases.json").write_text(json.dumps(metrics, indent=2) + "\n")
            print(variant, seed, json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
