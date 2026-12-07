"""Drive against one MCTS opponent with a calibrated speed cap."""

import argparse
import csv
import gzip
import signal
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from typing import TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.belief import signed_distance
from racing.algorithms.online_mcts.options import Options
from racing.helpers.config import ROOT, DriverConfig, RaceConfig, RaceResult
from racing.helpers.environment import DT, RaceEnvironment
from racing.helpers.live import encode_frame
from racing.helpers.racing_dataclasses import Action, Observation
from racing.helpers.session import run_session


class HumanOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    cap_kmh: float = Field(default=352, ge=100, le=352)
    budget_ms: float = Field(default=4, ge=0, le=20)
    laps: int = Field(default=3, ge=1, le=10)
    seed: int = Field(default=7, ge=0, le=4294967279)
    output: Path


def chasing_config(options: HumanOptions) -> RaceConfig:
    planner = Options(
        normal_speed_kmh=min(options.cap_kmh, 319),
        boost_speed_kmh=options.cap_kmh,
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
        pace_live_frames=True,
        laps=options.laps,
        seconds=options.laps * 180,
        seed=options.seed,
        output=options.output,
        opponent_range=10000,
    )


class ChasingEnvironment(RaceEnvironment):
    def reset(self) -> dict[str, Observation]:
        super().reset()
        human, ai = self.racers
        human.state = human.simulator.reset(0.01)
        assert isinstance(ai.driver, MCTSDriver)
        ai.state = ai.simulator.reset(-6.99, ai.driver.bank.lane(0, -6.99))
        return self.observations()

    def step(self, actions: dict[str, Action] | None = None) -> dict[str, Observation]:
        human, ai = self.racers
        if actions is None or human.name not in actions or ai.finished or ai.failure:
            return super().step(actions)
        driver = ai.driver
        assert isinstance(driver, MCTSDriver)
        station, _ = driver.bank.project(human.state.x, human.state.y)
        gap = signed_distance(station, ai.state.station, ai.state.lap_length)
        now = self.steps * DT
        if driver.opponent_order(human.name, gap, now) >= 0:
            return super().step(actions)

        action = actions[human.name]
        cap = driver.leader_speed_cap(now - driver.lead_started[human.name])
        excess = human.state.speed - cap
        throttle = min(action.throttle, max(0.0, -excess / 0.7))
        brake = max(action.brake, min(0.18, max(0.0, excess * 0.08)))
        applied = replace(action, throttle=throttle, brake=brake)
        return super().step(actions | {human.name: applied})


RACE_OUTPUT = ROOT / "Build/online-mcts"
STORAGE_LIMIT_BYTES = 4_800_000_000


def check_storage() -> None:
    total = sum(
        path.stat().st_size for path in (ROOT / "Build").rglob("*")
        if path.is_file() and not path.is_symlink()
    )
    if total >= STORAGE_LIMIT_BYTES:
        raise RuntimeError("Generated build and race files reached 4.8 GB")


def guard_storage(stopped: Event) -> None:
    while not stopped.wait(1):
        try:
            check_storage()
        except (OSError, RuntimeError) as error:
            print(error, flush=True)
            signal.raise_signal(signal.SIGTERM)
            return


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
                        "side_spaces",
                        "target_correction_m",
                        "decision_time_s",
                        "decision_action",
                        "decision_ms",
                        "pace_fraction",
                        "pace_target_fraction",
                        "attack_remaining_m",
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
                        ";".join(driver.clearance.spaces),
                        driver.clearance.correction,
                        driver.last_decision_time,
                        -1 if decision is None else decision.action,
                        0 if decision is None else decision.seconds * 1000,
                        driver.pace,
                        driver.pace_target,
                        max(0.0, driver.attack_until - driver.progress),
                        racer.failure,
                        racer.finished,
                    ]
                )
            if environment.steps % 120 == 0 or environment.done:
                diagnostics.flush()
                states.flush()

        return run_session(config, environment_type=ChasingEnvironment, on_step=capture)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-kmh", type=float, default=352)
    parser.add_argument("--budget-ms", type=float, default=4)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    try:
        output = RACE_OUTPUT / f"ai-chasing-{datetime.now():%Y%m%d-%H%M%S-%f}"
        options = HumanOptions.model_validate(vars(parser.parse_args()) | {"output": output})
        config = chasing_config(options)
        check_storage()
    except (ValidationError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print("AI starts 7 m behind. Press throttle to start, P to pause, or Esc to exit.", flush=True)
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
