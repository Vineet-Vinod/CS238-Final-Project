"""Drive against one MCTS opponent with a calibrated speed cap."""

import argparse
import csv
import gzip
import os
import signal
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from typing import TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.experiment import check_storage
from racing.algorithms.online_mcts.options import Options
from racing.helpers.config import ROOT, DriverConfig, RaceConfig, RaceResult
from racing.helpers.environment import RaceEnvironment
from racing.helpers.live import encode_frame
from racing.helpers.session import run_session


class HumanOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    cap_kmh: float = Field(default=352, ge=100, le=352)
    budget_ms: float = Field(default=4, ge=0, le=20)
    laps: int = Field(default=3, ge=1, le=10)
    seed: int = Field(default=7, ge=0, le=4294967279)
    output: Path


def race_config(options: HumanOptions) -> RaceConfig:
    planner = Options(
        normal_speed_kmh=options.cap_kmh,
        boost_speed_kmh=options.cap_kmh,
        normal_speed_penalty_kmh=0,
        horizon_seconds=12,
        planning_step_seconds=0.5,
        loss_penalty=0.75,
        budget_ms=options.budget_ms,
    )
    return RaceConfig(
        racers=(
            DriverConfig(name="human", algorithm="human"),
            DriverConfig(
                name="AI",
                algorithm="racing.algorithms.online_mcts:make_driver",
                parameters=planner.model_dump(mode="json"),
            ),
        ),
        mode="live",
        follow="human",
        wait_for_human=True,
        laps=options.laps,
        seconds=options.laps * 180,
        seed=options.seed,
        output=options.output,
        opponent_range=10000,
    )


def guard_storage(stopped: Event) -> None:
    while not stopped.wait(1):
        try:
            check_storage()
        except (OSError, RuntimeError) as error:
            print(f"Storage guard: {error}", flush=True)
            os.kill(os.getpid(), signal.SIGKILL)


def run_recorded(config: RaceConfig) -> RaceResult:
    with ExitStack() as captures:
        diagnostics: TextIO | None = None
        states: gzip.GzipFile | None = None
        statuses: dict[str, tuple[str, bool]] = {}

        def capture(environment: RaceEnvironment) -> None:
            nonlocal diagnostics, states
            changed = any(statuses.get(r.name) != (r.failure, r.finished) for r in environment.racers)
            if environment.steps % 4 and not changed and not environment.done:
                return
            if diagnostics is None:
                diagnostics = captures.enter_context(
                    (config.output / "AI-decisions.csv").open("w", newline="")
                )
                states = captures.enter_context(
                    gzip.GzipFile(config.output / "states.bin.gz", "wb", compresslevel=1, mtime=0)
                )
                csv.writer(diagnostics).writerow(
                    [
                        "time_s",
                        "car",
                        "source",
                        "target",
                        "mode",
                        "side_spaces",
                        "target_correction_m",
                        "decision_time_s",
                        "decision_action",
                        "decision_ms",
                        "failure",
                        "finished",
                    ]
                )
            assert states is not None
            states.write(encode_frame(environment, 0))
            writer = csv.writer(diagnostics)
            for racer in environment.racers:
                statuses[racer.name] = racer.failure, racer.finished
                driver = racer.driver
                if not isinstance(driver, MCTSDriver):
                    continue
                decision = driver.decision
                writer.writerow(
                    [
                        environment.steps / 120,
                        racer.name,
                        driver.source,
                        driver.target,
                        driver.mode,
                        ";".join(driver.clearance.spaces),
                        driver.clearance.correction,
                        driver.last_decision_time,
                        -1 if decision is None else decision.action,
                        0 if decision is None else decision.seconds * 1000,
                        racer.failure,
                        racer.finished,
                    ]
                )
            if environment.steps % 120 == 0 or environment.done:
                diagnostics.flush()
                states.flush()

        return run_session(config, capture)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-kmh", type=float, default=352)
    parser.add_argument("--budget-ms", type=float, default=4)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "Build/online-mcts" / f"human-{datetime.now():%Y%m%d-%H%M%S-%f}",
    )
    try:
        options = HumanOptions.model_validate(vars(parser.parse_args()))
        config = race_config(options)
        check_storage()
    except (ValidationError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"AI cap: {options.cap_kmh:g} km/h. Press throttle when ready; P pauses, Esc exits.", flush=True)
    print(f"Results: {config.output}", flush=True)
    stopped = Event()
    monitor = Thread(target=guard_storage, args=(stopped,), daemon=True)
    monitor.start()
    try:
        result = run_recorded(config)
    finally:
        stopped.set()
        monitor.join()
    for racer in result.racers:
        laps = ", ".join(f"{lap.seconds:.2f}s{' invalid' if not lap.valid else ''}" for lap in racer.laps)
        print(f"{racer.name}: {laps or 'no completed laps'} {racer.failure}", flush=True)


if __name__ == "__main__":
    main()
