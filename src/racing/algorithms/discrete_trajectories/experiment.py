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

from racing.algorithms.discrete_trajectories import (
    ROLLOUT_STEPS,
    DiscreteDriver,
    Options,
    lookup,
    race_config,
)
from racing.algorithms.discrete_trajectories.bank import build_bank
from racing.algorithms.discrete_trajectories.discrete_trajectories_dataclasses import (
    PassEvent,
    TrajectoryBank,
)
from racing.helpers.config import ROOT
from racing.helpers.environment import DT, RaceEnvironment
from racing.helpers.files import atomic_write
from racing.helpers.live import LiveSession
from racing.helpers.telemetry import TELEMETRY_HEADER, telemetry_row


class RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    trajectories: int = Field(default=100, ge=4, le=256)
    racers: int = Field(default=2, ge=1, le=16)
    laps: int = Field(default=3, ge=1, le=10)
    start_line: int | None = Field(default=None, ge=0, le=255)
    grid_lines: tuple[int, ...] | None = None
    seed: int = Field(default=7, ge=0, le=4294967279)
    seconds: float = Field(default=300, ge=1, le=600)
    output: Path
    live: bool = False
    fixed: bool = False
    synchronized: bool = False
    leader_scale: float = Field(default=1.0, ge=0.4, le=1)
    free_rollout: bool = False
    cooperative: bool = True
    normal_speed_kmh: float = Field(default=400, ge=100, le=400)
    boost_speed_kmh: float = Field(default=400, ge=100, le=400)
    boost_distance: float = Field(default=160, ge=10, le=160)
    dropout: float = Field(default=0, ge=0, le=1)
    measurement_noise: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_output(self) -> Self:
        self.output.resolve().relative_to(ROOT / "Build")
        if self.start_line is not None and self.start_line >= self.trajectories:
            raise ValueError("Start line must be in the trajectory bank")
        if self.grid_lines is not None:
            if self.start_line is not None:
                raise ValueError("Choose grid lines or a shared start line")
            if len(self.grid_lines) != self.racers or any(
                line < 0 or line >= self.trajectories for line in self.grid_lines
            ):
                raise ValueError("Choose one valid trajectory per car")
        Options(normal_speed_kmh=self.normal_speed_kmh, boost_speed_kmh=self.boost_speed_kmh)
        return self


class Arguments(argparse.Namespace):
    trajectories: int
    racers: int
    laps: int
    start_line: int | None
    grid_lines: list[int] | None
    seed: int
    seconds: float
    output: Path
    live: bool
    fixed: bool
    synchronized: bool
    leader_scale: float
    free_rollout: bool
    cooperative: bool
    normal_speed_kmh: float
    boost_speed_kmh: float
    boost_distance: float
    dropout: float
    measurement_noise: float


def choose_grid_lines(bank: TrajectoryBank, cars: int, fixed_line: int | None) -> list[int]:
    if fixed_line is not None:
        return [fixed_line] * cars
    selected = [0]
    for index in range(1, cars):
        lanes = lookup(
            bank.offsets,
            np.arange(len(bank.offsets)),
            np.full(len(bank.offsets), 0.01 - index * 7),
            bank.policy.lap_length,
        )
        separation = np.min(np.abs(lanes[:, None] - lanes[selected]), axis=1)
        score = separation - 0.01 * (bank.validated_laps - bank.validated_laps[0])
        score[bank.validated_laps > bank.validated_laps[0] * 1.02] = -np.inf
        selected.append(int(np.argmax(score)))
    return selected


def run(options: RunOptions) -> dict[str, object]:
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    initial = race_config(
        options.trajectories, options.racers, options.seed, options.seconds, not options.fixed
    )
    began = time.perf_counter()
    bank = build_bank(initial.data / "silverstone.ffline", initial.data, options.trajectories, 0.01, 1200)
    lines = (
        list(options.grid_lines)
        if options.grid_lines is not None
        else choose_grid_lines(bank, options.racers, options.start_line)
    )
    racers = tuple(
        racer.model_copy(
            update={
                "parameters": {
                    **racer.parameters,
                    "synchronized": options.synchronized,
                    "leader_scale": options.leader_scale,
                    "traffic_rollout": not options.free_rollout,
                    "cooperative": options.cooperative,
                    "normal_speed_kmh": options.normal_speed_kmh,
                    "boost_speed_kmh": options.boost_speed_kmh,
                    "boost_distance": options.boost_distance,
                    "initial_line": lines[index],
                    "dropout": options.dropout,
                    "measurement_noise": options.measurement_noise,
                }
            }
        )
        for index, racer in enumerate(initial.racers)
    )
    config = initial.model_copy(
        update={
            "racers": racers,
            "laps": options.laps,
            "output": output,
            "mode": "live" if options.live else "headless",
        }
    )
    atomic_write(output / "config.json", config.model_dump_json(indent=2) + "\n")
    frames: list[float] = []
    passes = 0
    corner_passes = 0
    pass_events: list[PassEvent] = []
    contacts = 0
    order: dict[tuple[int, int], int] = {}
    with ExitStack() as stack:
        environment = stack.enter_context(RaceEnvironment(config))
        setup = time.perf_counter() - began
        for index, racer in enumerate(environment.racers):
            line_id = lines[index]
            station = 0.01 - index * 7
            coordinate = station % bank.policy.lap_length / bank.policy.lap_length * bank.offsets.shape[1]
            first = int(coordinate)
            fraction = coordinate - first
            lane = float(
                bank.offsets[line_id, first] * (1 - fraction)
                + bank.offsets[line_id, (first + 1) % bank.offsets.shape[1]] * fraction
            )
            racer.state = racer.simulator.reset(station, lane)
        with (output / "trajectory-checks.csv").open("w", newline="") as stream:
            checks = csv.writer(stream)
            checks.writerow(("line", "native_valid_stint", "native_pushlap_s"))
            for line, seconds in enumerate(bank.validated_laps):
                checks.writerow((line, True, seconds))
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
            (
                "time_s",
                "car",
                "line",
                "target",
                "station_m",
                "speed_mps",
                "x_m",
                "y_m",
                "heading",
                "active",
                "pace",
                "yield_to",
                "speed_cap_kmh",
                "boost_to",
            )
        )
        live = stack.enter_context(LiveSession(config)) if options.live else None
        frame = 0.0
        cpu_frame = 0.0
        cpu_frames: list[float] = []
        maximum_speeds = {racer.name: 0.0 for racer in environment.racers}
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
            cpu_began = time.process_time()
            environment.step()
            cpu_frame += (time.process_time() - cpu_began) * 1000
            frame += (time.perf_counter() - began) * 1000
            if environment.steps % 2 == 0:
                frames.append(frame)
                frame = 0
                cpu_frames.append(cpu_frame)
                cpu_frame = 0
            for racer in environment.racers:
                maximum_speeds[racer.name] = max(maximum_speeds[racer.name], racer.state.speed * 3.6)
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
                            overtaker, passed = (a, b) if current > 0 else (b, a)
                            corner = abs(overtaker.state.yaw_rate) > 0.1
                            if corner:
                                corner_passes += 1
                            pass_events.append(
                                PassEvent(
                                    environment.steps * DT,
                                    overtaker.name,
                                    passed.name,
                                    overtaker.state.station,
                                    abs(difference),
                                    abs(a.state.lane - b.state.lane),
                                    corner,
                                )
                            )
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
                            driver.pace,
                            driver.yield_to or "",
                            driver.speed_cap * 3.6,
                            driver.boost_to or "",
                        )
                    )
        result = environment.result()
        contacts = sum(racer.contact_count for racer in result.racers) // 2
        atomic_write(output / "results.json", result.model_dump_json(indent=2) + "\n")
        with (output / "passes.csv").open("w", newline="") as stream:
            events = csv.writer(stream)
            events.writerow(
                ("time_s", "overtaker", "passed", "station_m", "order_gap_m", "lateral_gap_m", "corner")
            )
            for event in pass_events:
                events.writerow(
                    (
                        event.time_seconds,
                        event.overtaker,
                        event.passed,
                        event.station_metres,
                        event.order_gap_metres,
                        event.lateral_gap_metres,
                        event.corner,
                    )
                )
        decisions = 0
        switches = 0
        space_events = 0
        maximum_decision = 0.0
        maximum_cpu_decision = 0.0
        for racer in environment.racers:
            if isinstance(racer.driver, DiscreteDriver):
                decisions += racer.driver.stats.decisions
                switches += racer.driver.stats.switches
                space_events += racer.driver.stats.space_events
                maximum_decision = max(maximum_decision, racer.driver.stats.maximum_seconds * 1000)
                maximum_cpu_decision = max(
                    maximum_cpu_decision, racer.driver.stats.maximum_cpu_seconds * 1000
                )
        timings = np.array(frames or [frame])
        summary: dict[str, object] = {
            "circuit": "silverstone",
            "trajectories": options.trajectories,
            "cars": options.racers,
            "laps": options.laps,
            "start_line": options.start_line,
            "grid_lines": lines,
            "seed": options.seed,
            "seconds": environment.steps * DT,
            "planning": not options.fixed,
            "synchronized": options.synchronized,
            "leader_scale": options.leader_scale,
            "traffic_rollout": not options.free_rollout,
            "cooperative": options.cooperative,
            "rollout_seconds": ROLLOUT_STEPS * 0.25,
            "normal_speed_kmh": options.normal_speed_kmh,
            "boost_speed_kmh": options.boost_speed_kmh,
            "boost_distance_m": options.boost_distance,
            "dropout": options.dropout,
            "measurement_noise": options.measurement_noise,
            "maximum_speeds_kmh": maximum_speeds,
            "lap_times_s": {racer.name: [lap.seconds for lap in racer.laps] for racer in result.racers},
            "boost_events": sum(
                racer.driver.stats.boosts
                for racer in environment.racers
                if isinstance(racer.driver, DiscreteDriver)
            ),
            "boost_car_seconds": sum(
                racer.driver.stats.boost_seconds
                for racer in environment.racers
                if isinstance(racer.driver, DiscreteDriver)
            ),
            "recovery_car_seconds": sum(
                racer.driver.stats.recovery_seconds
                for racer in environment.racers
                if isinstance(racer.driver, DiscreteDriver)
            ),
            "yield_events": sum(
                racer.driver.stats.yields
                for racer in environment.racers
                if isinstance(racer.driver, DiscreteDriver)
            ),
            "yield_car_seconds": sum(
                racer.driver.stats.yield_seconds
                for racer in environment.racers
                if isinstance(racer.driver, DiscreteDriver)
            ),
            "converged": True,
            "iterations": bank.iterations,
            "bellman_residual": bank.residual,
            "minimum_line_rms_m": bank.minimum_separation,
            "fastest_profile_lap_s": float(np.min(bank.profile_laps)),
            "slowest_profile_lap_s": float(np.max(bank.profile_laps)),
            "native_validated_trajectories": len(bank.validated_laps),
            "fastest_native_pushlap_s": float(np.min(bank.validated_laps)),
            "slowest_native_pushlap_s": float(np.max(bank.validated_laps)),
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
                    bank.validated_laps,
                )
            ),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "tick_p50_ms": float(np.percentile(timings, 50)),
            "tick_p95_ms": float(np.percentile(timings, 95)),
            "tick_p99_ms": float(np.percentile(timings, 99)),
            "tick_max_ms": float(np.max(timings)),
            "tick_cpu_p99_ms": float(np.percentile(cpu_frames or [cpu_frame], 99)),
            "tick_cpu_max_ms": float(np.max(cpu_frames or [cpu_frame])),
            "decision_max_ms": maximum_decision,
            "decision_cpu_max_ms": maximum_cpu_decision,
            "decisions": decisions,
            "switches": switches,
            "space_events": space_events,
            "clean_passes": passes,
            "first_pass_s": pass_events[0].time_seconds if pass_events else None,
            "all_laps_valid": all(
                racer.laps and all(lap.valid for lap in racer.laps) for racer in result.racers
            ),
            "all_stints_valid": all(
                racer.finished and not racer.failure and all(lap.valid for lap in racer.laps)
                for racer in result.racers
            ),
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
    parser.add_argument("--racers", type=int, default=2)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--start-line", type=int)
    parser.add_argument("--grid-lines", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seconds", type=float, default=300)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    parser.add_argument("--output", type=Path, default=ROOT / "Build/discrete-racing" / stamp)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--synchronized", action="store_true")
    parser.add_argument("--leader-scale", type=float, default=1.0)
    parser.add_argument("--free-rollout", action="store_true")
    parser.add_argument("--no-cooperation", dest="cooperative", action="store_false")
    parser.add_argument("--normal-speed-kmh", type=float, default=400)
    parser.add_argument("--boost-speed-kmh", type=float, default=400)
    parser.add_argument("--boost-distance", type=float, default=160)
    parser.add_argument("--dropout", type=float, default=0)
    parser.add_argument("--measurement-noise", type=float, default=0)
    args = parser.parse_args(namespace=Arguments())
    try:
        run(RunOptions.model_validate(vars(args)))
    except (ValidationError, ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
