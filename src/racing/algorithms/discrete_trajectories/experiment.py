import argparse
import csv
import json
import resource
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from racing.algorithms.discrete_trajectories import DiscreteDriver, race_config
from racing.algorithms.discrete_trajectories.bank import build_bank
from racing.helpers.config import ROOT
from racing.helpers.environment import DT, RaceEnvironment
from racing.helpers.files import atomic_write
from racing.helpers.live import LiveSession
from racing.helpers.telemetry import TELEMETRY_HEADER, telemetry_row


class RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    trajectories: int = Field(default=100, ge=4, le=256)
    racers: int = Field(default=12, ge=2, le=16)
    seed: int = Field(default=7, ge=0, le=4294967279)
    seconds: float = Field(default=180, ge=1, le=600)
    output: Path
    live: bool = False
    fixed: bool = False
    synchronized: bool = False

    @model_validator(mode="after")
    def validate_output(self) -> Self:
        self.output.resolve().relative_to(ROOT / "Build")
        return self


class Arguments(argparse.Namespace):
    trajectories: int
    racers: int
    seed: int
    seconds: float
    output: Path
    live: bool
    fixed: bool
    synchronized: bool


def run(options: RunOptions) -> dict[str, object]:
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    initial = race_config(
        options.trajectories, options.racers, options.seed, options.seconds, not options.fixed
    )
    racers = tuple(
        racer.model_copy(update={"parameters": {**racer.parameters, "synchronized": options.synchronized}})
        for racer in initial.racers
    )
    config = initial.model_copy(
        update={"racers": racers, "output": output, "mode": "live" if options.live else "headless"}
    )
    atomic_write(output / "config.json", config.model_dump_json(indent=2) + "\n")
    began = time.perf_counter()
    frames: list[float] = []
    passes = 0
    corner_passes = 0
    contacts = 0
    order: dict[tuple[int, int], int] = {}
    with ExitStack() as stack:
        environment = stack.enter_context(RaceEnvironment(config))
        setup = time.perf_counter() - began
        bank = build_bank(config.data / "silverstone.ffline", config.data, options.trajectories, 0.01, 1200)
        trajectories = stack.enter_context((output / "trajectories.csv").open("w", newline=""))
        writer = csv.writer(trajectories)
        writer.writerow(("line", "station_m", "x_m", "y_m", "speed_mps", "lane_m"))
        for line in range(options.trajectories):
            for sample in range(bank.offsets.shape[1]):
                writer.writerow(
                    (
                        line,
                        sample * bank.policy.lap_length / bank.offsets.shape[1],
                        *bank.positions[line, sample],
                        bank.speeds[line, sample],
                        bank.offsets[line, sample],
                    )
                )
        telemetry = []
        for racer in environment.racers:
            stream = stack.enter_context((output / f"{racer.name}.csv").open("w", newline=""))
            logger = csv.writer(stream)
            logger.writerow(TELEMETRY_HEADER)
            telemetry.append(logger)
        replay = stack.enter_context((output / "race.csv").open("w", newline=""))
        logger = csv.writer(replay)
        logger.writerow(
            ("time_s", "car", "line", "target", "station_m", "speed_mps", "x_m", "y_m", "heading", "active")
        )
        live = stack.enter_context(LiveSession(config)) if options.live else None
        frame = 0.0
        while not environment.done:
            if live and environment.steps % 4 == 0:
                try:
                    controls = live.exchange(environment)
                except (ConnectionError, OSError):
                    environment.reason = "viewer_closed"
                    break
                if controls.paused:
                    continue
            began = time.perf_counter()
            environment.step()
            frame += (time.perf_counter() - began) * 1000
            if environment.steps % 2 == 0:
                frames.append(frame)
                frame = 0
            for first, a in enumerate(environment.racers):
                for second in range(first + 1, len(environment.racers)):
                    b = environment.racers[second]
                    key = (first, second)
                    if a.failure or b.failure or a.finished or b.finished:
                        continue
                    difference = a.distance - b.distance - (first - second) * 7
                    current = 1 if difference > 5 else -1 if difference < -5 else 0
                    if current:
                        if key in order and order[key] != current:
                            passes += 1
                            if abs(a.state.yaw_rate) > 0.1:
                                corner_passes += 1
                        order[key] = current
            if (environment.steps - 1) % 8 == 0:
                for index, racer in enumerate(environment.racers):
                    telemetry[index].writerow(telemetry_row(environment, index))
                    driver = racer.driver
                    if not isinstance(driver, DiscreteDriver):
                        raise TypeError("Experiment requires DiscreteDriver")
                    state = racer.state
                    logger.writerow(
                        (
                            environment.steps * DT,
                            index,
                            driver.source,
                            driver.target,
                            state.station,
                            state.speed,
                            state.x,
                            state.y,
                            state.heading,
                            int(not racer.failure and not racer.finished),
                        )
                    )
        result = environment.result()
        contacts = sum(racer.contact_count for racer in result.racers) // 2
        atomic_write(output / "results.json", result.model_dump_json(indent=2) + "\n")
        decisions = 0
        switches = 0
        maximum_decision = 0.0
        maximum_cpu_decision = 0.0
        for racer in environment.racers:
            if isinstance(racer.driver, DiscreteDriver):
                decisions += racer.driver.stats.decisions
                switches += racer.driver.stats.switches
                maximum_decision = max(maximum_decision, racer.driver.stats.maximum_seconds * 1000)
                maximum_cpu_decision = max(
                    maximum_cpu_decision, racer.driver.stats.maximum_cpu_seconds * 1000
                )
        timings = np.array(frames or [frame])
        summary: dict[str, object] = {
            "circuit": "silverstone",
            "trajectories": options.trajectories,
            "cars": options.racers,
            "seed": options.seed,
            "seconds": environment.steps * DT,
            "planning": not options.fixed,
            "synchronized": options.synchronized,
            "converged": True,
            "iterations": bank.iterations,
            "bellman_residual": bank.residual,
            "minimum_line_rms_m": bank.minimum_separation,
            "fastest_profile_lap_s": float(np.min(bank.profile_laps)),
            "slowest_profile_lap_s": float(np.max(bank.profile_laps)),
            "setup_s": setup,
            "model_bytes": sum(
                array.nbytes
                for array in (
                    bank.positions,
                    bank.offsets,
                    bank.speeds,
                    bank.curvature,
                    bank.values,
                    bank.candidates,
                )
            ),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "tick_p50_ms": float(np.percentile(timings, 50)),
            "tick_p95_ms": float(np.percentile(timings, 95)),
            "tick_p99_ms": float(np.percentile(timings, 99)),
            "tick_max_ms": float(np.max(timings)),
            "decision_max_ms": maximum_decision,
            "decision_cpu_max_ms": maximum_cpu_decision,
            "decisions": decisions,
            "switches": switches,
            "clean_passes": passes,
            "clean_corner_passes": corner_passes,
            "overlap_episodes": contacts,
            "finished": sum(racer.finished for racer in result.racers),
            "failures": {racer.name: racer.failure for racer in result.racers if racer.failure},
            "simulator": "unchanged native vehicle physics; contact retires both cars",
        }
        atomic_write(output / "summary.json", json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate discrete trajectory beliefs in the unchanged simulator"
    )
    parser.add_argument("--trajectories", type=int, default=100)
    parser.add_argument("--racers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seconds", type=float, default=180)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    parser.add_argument("--output", type=Path, default=ROOT / "Build/discrete-racing" / stamp)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--synchronized", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    try:
        run(RunOptions.model_validate(vars(args)))
    except (ValidationError, ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
