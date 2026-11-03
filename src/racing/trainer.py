import csv
import json
import random
import resource
import signal
import time
from pathlib import Path
from types import FrameType

from racing.options import Options
from racing.policy import initialize, load, mutate, parse_canonical, serialize
from racing.report import result_json, save_report
from racing.simulator import Simulator


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def run(options: Options) -> int:
    started = time.perf_counter()
    directory = options.output
    if (directory / "initial.ffline").exists():
        raise ValueError("Output already contains a run; choose a fresh --output directory")
    stopped = False

    def stop(signum: int, frame: FrameType | None) -> None:
        nonlocal stopped
        stopped = True

    previous_int = signal.signal(signal.SIGINT, stop)
    previous_term = signal.signal(signal.SIGTERM, stop)
    evaluations = 0
    best_score = float("inf")
    best_valid = False

    def save_run() -> None:
        metadata = {
            "track": "silverstone", "method": "hillclimb", "implementation": "python",
            "seed": options.seed, "mutation_scale": options.mutation_scale,
            "evaluations": evaluations, "wall_seconds": time.perf_counter() - started,
            "peak_resident_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "physics_hz": 120, "fitness_lap": "pushlap", "required_clean_laps": 3,
            "data_directory": str(options.data), "initial_line": str(options.line) if options.line else "",
            "stop_reason": "interrupted" if stopped else "finished",
        }
        atomic_write(directory / "run.json", json.dumps(metadata, indent=2, allow_nan=False) + "\n")

    try:
        with Simulator(options.data) as simulator:
            best = load(options.line, simulator) if options.line else initialize(simulator, options)
            if options.feedforward is not None:
                best.controller.acceleration_feedforward = options.feedforward
            best = parse_canonical(simulator.normalize(serialize(best)))
            directory.mkdir(parents=True, exist_ok=True)
            atomic_write(directory / "initial.ffline", serialize(best))
            if options.command == "initialize":
                return 130 if stopped else 0
            print(f"data={options.data} method=hillclimb seed={options.seed} "
                  f"evaluations={options.evaluations} seconds={options.seconds}", flush=True)
            generator = random.Random(options.seed)
            maximum = options.evaluations if options.command == "train" else 1
            with (directory / "history.csv").open("w", newline="") as history:
                writer = csv.writer(history)
                writer.writerow(("evaluation", "wall_seconds", "valid", "pushlap_seconds", "distance_metres",
                                 "failure_station", "failure", "score", "best_score"))
                for iteration in range(maximum):
                    if stopped:
                        break
                    candidate = best if iteration == 0 else mutate(best, generator, iteration, options.mutation_scale)
                    text = simulator.normalize(serialize(candidate))
                    candidate = parse_canonical(text)
                    telemetry = directory / "telemetry.csv" if options.command == "evaluate" and (
                        options.telemetry or options.report) else None
                    result = simulator.evaluate(text, telemetry)
                    if result.score < best_score:
                        best, best_score, best_valid = candidate, result.score, result.valid
                        atomic_write(directory / "best.ffline", serialize(best))
                        atomic_write(directory / "best.json", result_json(result))
                    evaluations = iteration + 1
                    save_run()
                    elapsed = time.perf_counter() - started
                    writer.writerow((iteration, elapsed, int(result.valid), result.pushlap_seconds,
                                     result.distance_metres, result.failure_station_metres, result.failure,
                                     result.score, best_score))
                    history.flush()
                    print(f"evaluation={iteration} wall_s={elapsed:.3f} valid={int(result.valid)} "
                          f"push_s={result.pushlap_seconds:.3f} failure={result.failure} best={best_score:.3f}",
                          flush=True)
                    if options.report:
                        save_report(directory, result)
                    if elapsed >= options.seconds:
                        break
            save_run()
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)
    return 130 if stopped else 0 if best_valid else 2
