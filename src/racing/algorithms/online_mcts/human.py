"""Drive against one MCTS opponent with a calibrated speed cap."""

import argparse
import os
import signal
from datetime import datetime
from pathlib import Path
from threading import Event, Thread

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from racing.algorithms.online_mcts.experiment import check_storage
from racing.algorithms.online_mcts.options import Options
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.session import run_session


class HumanOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    cap_kmh: float = Field(default=300, ge=100, le=352)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-kmh", type=float, default=300)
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
        result = run_session(config)
    finally:
        stopped.set()
        monitor.join()
    for racer in result.racers:
        laps = ", ".join(f"{lap.seconds:.2f}s{' invalid' if not lap.valid else ''}" for lap in racer.laps)
        print(f"{racer.name}: {laps or 'no completed laps'} {racer.failure}", flush=True)


if __name__ == "__main__":
    main()
