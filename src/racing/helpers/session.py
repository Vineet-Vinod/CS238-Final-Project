import argparse
import csv
import resource
import signal
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from types import FrameType

from pydantic import JsonValue, TypeAdapter, ValidationError

from racing.helpers.config import ROOT, DriverConfig, RaceConfig, RaceResult
from racing.helpers.environment import RaceEnvironment
from racing.helpers.files import atomic_write
from racing.helpers.live import LiveSession
from racing.helpers.racing_dataclasses import Action
from racing.helpers.telemetry import TELEMETRY_HEADER, telemetry_row


class Arguments(argparse.Namespace):
    config: Path | None
    mode: str | None
    laps: int | None
    racers: int | None
    seconds: float | None
    output: Path | None
    seed: int | None


def run_session(
    config: RaceConfig,
    *,
    environment_type: type[RaceEnvironment] = RaceEnvironment,
    on_step: Callable[[RaceEnvironment], None] | None = None,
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
            environment = stack.enter_context(environment_type(config))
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
            while not environment.done and not stopped:
                if live and environment.steps % 4 == 0:
                    try:
                        controls = live.exchange(environment)
                    except (ConnectionError, OSError):
                        environment.reason = "viewer_closed"
                        break
                    if controls.paused or (waiting and controls.throttle < 0.1):
                        continue
                    waiting = False
                    if human:
                        actions = {human: Action(controls.steer, controls.throttle, controls.brake,
                                                 controls.automatic, controls.shift_up, controls.shift_down)}
                environment.step(actions)
                if on_step is not None:
                    on_step(environment)
                if writers and (environment.steps - 1) % 4 == 0:
                    for index, writer in enumerate(writers):
                        writer.writerow(telemetry_row(environment, index))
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
            result = environment.result()
            atomic_write(output / "results.json", result.model_dump_json(indent=2) + "\n")
            atomic_write(output / "resources.json", '{"peak_python_resident_kib": ' + str(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) + '}\n')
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
