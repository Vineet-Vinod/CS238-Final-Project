"""Compare fixed-budget control throughput and exact native driving traces."""

import argparse
import hashlib
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import astuple
from pathlib import Path

import numpy as np

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.experiment import RunOptions, check_storage, starting_grid
from racing.algorithms.online_mcts.options import Options
from racing.algorithms.online_mcts.parallel import parallel_controls
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import DT, RaceEnvironment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synchronized", action="store_true")
    args = parser.parse_args()
    options = RunOptions(
        cars=10,
        laps=10,
        seconds=args.seconds,
        seed=7,
        grid="staggered",
        workers=args.workers,
        planner=Options(
            horizon_seconds=12, planning_step_seconds=0.5, loss_penalty=0.75, synchronized=args.synchronized
        ),
        output=args.output,
    )
    if options.seconds <= 10:
        parser.error("Use more than ten seconds to include the warmup")
    check_storage()
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Choose an empty output directory")
    (output / "config.json").write_text(options.model_dump_json(indent=2) + "\n")
    bank = build_bank(options.planner.line.resolve(), ROOT / "Content/Data")
    config = RaceConfig(
        racers=tuple(
            DriverConfig(
                name=f"car-{i + 1}",
                algorithm="racing.algorithms.online_mcts:make_driver",
                parameters=options.planner.model_dump(mode="json"),
            )
            for i in range(options.cars)
        ),
        laps=10,
        seconds=max(1500, options.seconds),
        seed=7,
        output=output,
        opponent_range=10000,
        fail_on_invalid=True,
    )
    frames: list[float] = []
    cpu_frames: list[float] = []
    digest = hashlib.sha256()
    frame = cpu_frame = 0.0
    with ExitStack() as stack:
        environment = stack.enter_context(RaceEnvironment(config))
        pool = (
            stack.enter_context(ThreadPoolExecutor(max_workers=options.workers))
            if options.workers > 1
            else None
        )
        for racer, slot in zip(environment.racers, starting_grid(options, bank), strict=True):
            racer.state = racer.simulator.reset(slot.station, slot.lane)
        started, cpu_started = time.perf_counter(), time.process_time()
        for step in range(round(options.seconds / DT)):
            if environment.done:
                break
            began, cpu_began = time.perf_counter(), time.process_time()
            environment.step(parallel_controls(environment, pool) if pool is not None else None)
            frame += (time.perf_counter() - began) * 1000
            cpu_frame += (time.process_time() - cpu_began) * 1000
            if step % 2 == 1:
                if step >= 10 / DT:
                    frames.append(frame)
                    cpu_frames.append(cpu_frame)
                frame = cpu_frame = 0.0
            rows: list[tuple[float, ...]] = []
            for racer in environment.racers:
                driver = racer.driver
                if not isinstance(driver, MCTSDriver):
                    raise TypeError("Expected an MCTS driver")
                rows.append(
                    astuple(racer.state)
                    + astuple(driver.last_action)
                    + (driver.source, driver.target, driver.mode)
                )
            digest.update(np.asarray(rows, dtype=np.float64).tobytes())
            if step % 1200 == 0:
                check_storage()
        wall, cpu = time.perf_counter() - started, time.process_time() - cpu_started
        result = {
            "workers": options.workers,
            "synchronized": options.planner.synchronized,
            "seconds": options.seconds,
            "simulated_seconds": environment.steps * DT,
            "warmup": 10,
            "wall_s": wall,
            "cpu_s": cpu,
            "cpu_over_wall": cpu / wall,
            "frame_p50_ms": float(np.percentile(frames, 50)),
            "frame_p99_ms": float(np.percentile(frames, 99)),
            "frame_max_ms": max(frames),
            "cpu_frame_max_ms": max(cpu_frames),
            "trajectory_sha256": digest.hexdigest(),
            "failures": {r.name: r.failure for r in environment.racers if r.failure},
            "rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
