import argparse
import csv
import json
import resource
import signal
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from types import FrameType

import numpy as np
from pydantic import JsonValue, TypeAdapter, ValidationError

from racing.helpers.config import ROOT, DriverConfig, RaceConfig, RaceResult
from racing.helpers.environment import RaceEnvironment
from racing.helpers.files import atomic_write
from racing.helpers.live import LiveSession
from racing.helpers.racing_dataclasses import Action, ExchangeTimings
from racing.helpers.telemetry import TELEMETRY_HEADER, telemetry_row
from racing.helpers.timing import monitor_gc


class Arguments(argparse.Namespace):
    config: Path | None
    mode: str | None
    laps: int | None
    racers: int | None
    seconds: float | None
    output: Path | None
    seed: int | None


def run_session(
    config: RaceConfig, on_step: Callable[[RaceEnvironment], None] | None = None
) -> RaceResult:
    output = config.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory for this race")
    atomic_write(output / "config.json", config.model_dump_json(indent=2) + "\n")
    stopped = False

    def stop(signum: int, frame: FrameType | None) -> None:
        nonlocal stopped
        stopped = True

    old_int = signal.signal(signal.SIGINT, stop)
    old_term = signal.signal(signal.SIGTERM, stop)
    try:
        with ExitStack() as stack:
            environment = stack.enter_context(RaceEnvironment(config))
            writers = []
            if config.telemetry:
                for racer in environment.racers:
                    file = stack.enter_context((output / f"{racer.name}.csv").open("w", newline=""))
                    writer = csv.writer(file)
                    writer.writerow(TELEMETRY_HEADER)
                    writers.append(writer)
            live = stack.enter_context(LiveSession(config)) if config.mode == "live" else None
            human = next((racer.name for racer in config.racers if racer.algorithm == "human"), None)
            actions: dict[str, Action] = {}
            waiting = config.wait_for_human
            compute_frames: list[float] = []
            live_intervals: list[float] = []
            frame_compute_ms = 0.0
            last_live_update: float | None = None
            began_session = time.perf_counter()
            timing_stream = stack.enter_context((output / "timings.csv").open("w", newline=""))
            timing_writer = csv.writer(timing_stream)
            phase_names = (
                "observations_ms", "controllers_ms", "physics_ms", "bookkeeping_ms", "contacts_ms",
                "compute_cpu_ms", "recording_ms", "recording_cpu_ms", "telemetry_ms",
                "timing_write_previous_ms", "packet_ms", "send_ms", "receive_ms", "decode_ms",
                "pace_ms", "deadline_lateness_ms", "send_interval_ms", "reply_interval_ms",
                "gc_ms", "gc_collections", "gc_generation_two",
            )
            timing_writer.writerow(["simulation_seconds", "wall_seconds", "compute_ms", "live_update_interval_ms", *phase_names])
            phase_samples: dict[str, list[float]] = {name: [] for name in phase_names}
            work = {name: 0.0 for name in phase_names[:9]}
            previous_write_ms = 0.0
            gc_stats = stack.enter_context(monitor_gc())
            last_gc_ms = gc_stats.elapsed_ms
            last_gc_count = gc_stats.collections
            last_gc_two = gc_stats.generation_two

            def log_frame(interval: float, exchange: ExchangeTimings) -> None:
                nonlocal previous_write_ms, last_gc_ms, last_gc_count, last_gc_two
                values = (
                    work["observations_ms"], work["controllers_ms"], work["physics_ms"],
                    work["bookkeeping_ms"], work["contacts_ms"], work["compute_cpu_ms"],
                    work["recording_ms"], work["recording_cpu_ms"], work["telemetry_ms"], previous_write_ms,
                    exchange.packet_ms, exchange.send_ms, exchange.receive_ms, exchange.decode_ms,
                    exchange.pace_ms, exchange.lateness_ms, exchange.send_interval_ms, exchange.reply_interval_ms,
                    gc_stats.elapsed_ms - last_gc_ms, float(gc_stats.collections - last_gc_count),
                    float(gc_stats.generation_two - last_gc_two),
                )
                last_gc_ms, last_gc_count, last_gc_two = gc_stats.elapsed_ms, gc_stats.collections, gc_stats.generation_two
                for name, value in zip(phase_names, values, strict=True):
                    phase_samples[name].append(value)
                began_write = time.perf_counter()
                timing_writer.writerow([environment.steps / 120, time.perf_counter() - began_session,
                                        frame_compute_ms, interval, *values])
                if environment.steps % 120 == 0:
                    timing_stream.flush()
                previous_write_ms = (time.perf_counter() - began_write) * 1000
                for name in work:
                    work[name] = 0.0
            while not environment.done and not stopped:
                if live and environment.steps % 4 == 0:
                    try:
                        controls = live.exchange(environment)
                    except (ConnectionError, OSError):
                        environment.reason = "viewer_closed"
                        break
                    now = time.perf_counter()
                    if controls.paused or (waiting and controls.throttle < 0.1):
                        last_live_update = None
                        last_gc_ms, last_gc_count, last_gc_two = gc_stats.elapsed_ms, gc_stats.collections, gc_stats.generation_two
                        continue
                    waiting = False
                    interval = (now - last_live_update) * 1000 if last_live_update is not None else 0.0
                    if last_live_update is not None:
                        live_intervals.append(interval)
                    last_live_update = now
                    log_frame(interval, live.last_timing)
                    frame_compute_ms = 0.0
                    if human:
                        actions = {human: Action(controls.steer, controls.throttle, controls.brake,
                                                 controls.automatic, controls.shift_up, controls.shift_down)}
                began_step = time.perf_counter()
                environment.step(actions)
                frame_compute_ms += (time.perf_counter() - began_step) * 1000
                timing = environment.last_timing
                work["observations_ms"] += timing.observations_ms
                work["controllers_ms"] += timing.controllers_ms
                work["physics_ms"] += timing.physics_ms
                work["bookkeeping_ms"] += timing.bookkeeping_ms
                work["contacts_ms"] += timing.contacts_ms
                work["compute_cpu_ms"] += timing.cpu_ms
                if on_step is not None:
                    began_record, cpu_record = time.perf_counter(), time.thread_time()
                    on_step(environment)
                    work["recording_ms"] += (time.perf_counter() - began_record) * 1000
                    work["recording_cpu_ms"] += (time.thread_time() - cpu_record) * 1000
                if environment.steps % 4 == 0:
                    compute_frames.append(frame_compute_ms)
                    if live is None:
                        log_frame(0.0, ExchangeTimings())
                        frame_compute_ms = 0.0
                if writers and (environment.steps - 1) % 4 == 0:
                    began_telemetry = time.perf_counter()
                    for index, writer in enumerate(writers):
                        writer.writerow(telemetry_row(environment, index))
                    work["telemetry_ms"] += (time.perf_counter() - began_telemetry) * 1000
                if human and human in actions:
                    action = actions[human]
                    actions[human] = Action(action.steer, action.throttle, action.brake, action.automatic)
            if stopped:
                environment.reason = "interrupted"
            if live and environment.done and environment.reason not in ("viewer_closed", "interrupted"):
                try:
                    live.exchange(environment)
                except (ConnectionError, OSError):
                    pass
            if environment.steps % 4:
                compute_frames.append(frame_compute_ms)
            result = environment.result()
            atomic_write(output / "results.json", result.model_dump_json(indent=2) + "\n")
            resources: dict[str, JsonValue] = {
                "peak_python_resident_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "wall_seconds_including_wait_and_pause": time.perf_counter() - began_session,
                "simulated_seconds": result.simulated_seconds,
                "simulation_compute_seconds": sum(compute_frames) / 1000,
                "live_update_target_ms": 1000 / 30,
            }
            for name, samples in (
                ("compute_frame_ms", compute_frames),
                ("live_update_interval_ms", live_intervals),
            ):
                if samples:
                    resources[name] = {
                        "count": len(samples),
                        "p50": float(np.percentile(samples, 50)),
                        "p99": float(np.percentile(samples, 99)),
                        "max": max(samples),
                        "over_50_ms": sum(value > 50 for value in samples),
                    }
            stages: dict[str, JsonValue] = {}
            for name, samples in phase_samples.items():
                if samples:
                    stages[name] = {
                        "p50": float(np.percentile(samples, 50)), "p99": float(np.percentile(samples, 99)),
                        "max": max(samples), "sum": sum(samples),
                    }
            resources["phases"] = stages
            resources["live_pacing"] = config.live_pacing
            resources["render_fps"] = config.render_fps
            atomic_write(output / "resources.json", json.dumps(resources, indent=2) + "\n")
            return result
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)


def main(default: RaceConfig | None = None) -> int:
    parser = argparse.ArgumentParser(description="Configure and run Python racing policies on the game simulator")
    parser.add_argument("--config", type=Path, help="JSON race configuration")
    parser.add_argument("--mode", choices=("headless", "live"))
    parser.add_argument("--laps", type=int)
    parser.add_argument("--racers", type=int, help="Generate this many follow_line racers; replaces config racers")
    parser.add_argument("--seconds", type=float, help="Maximum simulated seconds")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(namespace=Arguments())
    try:
        values: dict[str, object] = dict(TypeAdapter(dict[str, JsonValue]).validate_json(
            args.config.read_text())) if args.config else (default.model_dump() if default else {})
        if args.output is None and (not args.config or "output" not in values):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            values["output"] = ROOT / "Build/racing/sessions" / stamp
        for field in ("mode", "laps", "seconds", "output", "seed"):
            value = getattr(args, field)
            if value is not None:
                values[field] = value
        if args.racers is not None:
            if not 1 <= args.racers <= 16:
                raise ValueError("--racers must be between 1 and 16")
            values["racers"] = tuple(DriverConfig(name=f"racer-{i + 1}", algorithm="follow_line") for i in range(args.racers))
            values["follow"] = None
        config = RaceConfig.model_validate(values)
        print(f"mode={config.mode} racers={len(config.racers)} laps={config.laps} output={config.output}", flush=True)
        result = run_session(config)
        for racer in result.racers:
            times = ", ".join(f"{lap.seconds:.3f}{'' if lap.valid else ' invalid'}" for lap in racer.laps)
            print(f"{racer.name}: {times or 'no completed laps'} {racer.failure}", flush=True)
        print(f"reason={result.reason} results={config.output / 'results.json'}", flush=True)
        return 0 if all(racer.finished and all(lap.valid for lap in racer.laps) for racer in result.racers) else 2
    except (ValidationError, ValueError, RuntimeError, OSError, ImportError, AttributeError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
