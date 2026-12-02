"""Native two-car evaluation of the position-observation MCTS policy."""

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

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.options import Options
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import RaceEnvironment


class RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    cars: int = Field(default=2, ge=1, le=16)
    laps: int = Field(default=3, ge=1, le=10)
    seconds: float = Field(default=320, ge=1, le=1000)
    seed: int = Field(default=7, ge=0, le=4294967279)
    grid_lines: tuple[int, ...] | None = None
    output: Path
    planner: Options = Options()

    @model_validator(mode="after")
    def validate_run(self) -> Self:
        self.output.resolve().relative_to(ROOT / "Build")
        if self.grid_lines is not None and (
            len(self.grid_lines) != self.cars
            or any(line < 0 or line >= self.planner.trajectories for line in self.grid_lines)
        ):
            raise ValueError("Specify one valid grid trajectory per car")
        return self


def run(options: RunOptions) -> dict[str, object]:
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    started = time.perf_counter()
    bank = build_bank(options.planner.line.resolve(), ROOT / "Content/Data", options.planner.trajectories)
    lines = options.grid_lines or (options.planner.initial_line,) * options.cars
    racers = tuple(
        DriverConfig(
            name=f"car-{index + 1}",
            algorithm="racing.algorithms.online_mcts:make_driver",
            parameters={**options.planner.model_dump(mode="json"), "initial_line": lines[index]},
        )
        for index in range(options.cars)
    )
    config = RaceConfig(
        racers=racers,
        laps=options.laps,
        seconds=options.seconds,
        seed=options.seed,
        output=output,
        opponent_range=10000,
        fail_on_invalid=True,
    )
    (output / "config.json").write_text(config.model_dump_json(indent=2) + "\n")
    (output / "experiment.json").write_text(options.model_dump_json(indent=2) + "\n")
    timings: list[float] = []
    cpu_timings: list[float] = []
    events: list[tuple[float, str, str, float, float, float, bool]] = []
    order: dict[tuple[int, int], int] = {}
    decisions: list[float] = []
    speeds = {racer.name: 0.0 for racer in racers}
    last_logged = {racer.name: -1.0 for racer in racers}
    with ExitStack() as stack:
        environment = stack.enter_context(RaceEnvironment(config))
        drivers: list[MCTSDriver] = []
        for index, racer in enumerate(environment.racers):
            if not isinstance(racer.driver, MCTSDriver):
                raise TypeError("Expected an MCTS driver")
            drivers.append(racer.driver)
            station = 0.01 - index * 7
            racer.state = racer.simulator.reset(station, bank.lane(lines[index], station))
        setup = time.perf_counter() - started
        trajectory_stream = stack.enter_context((output / "trajectories.csv").open("w", newline=""))
        writer = csv.writer(trajectory_stream)
        writer.writerow(["line", "station_m", "x_m", "y_m", "speed_mps", "lane_m"])
        for line in range(options.planner.trajectories):
            for sample, point in enumerate(bank.positions[line]):
                writer.writerow(
                    [
                        line,
                        sample * bank.policy.lap_length / bank.offsets.shape[1],
                        *point,
                        bank.speeds[line, sample],
                        bank.offsets[line, sample],
                    ]
                )
        race_stream = stack.enter_context((output / "race.csv").open("w", newline=""))
        race_writer = csv.writer(race_stream)
        race_writer.writerow(
            [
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
                "profile_mps",
                "target_mps",
                "collision_limit_mps",
                "traffic_limit_mps",
                "tracking_excess_m",
                "blend_fraction",
                "throttle",
                "brake",
                "steer",
                "planned_acceleration_mps2",
            ]
        )
        decision_stream = stack.enter_context((output / "decisions.csv").open("w", newline=""))
        decision_writer = csv.writer(decision_stream)
        decision_writer.writerow(
            [
                "time_s",
                "car",
                "source",
                "target",
                "mode",
                "eligible",
                "iterations",
                "nodes",
                "depth",
                "search_ms",
                "selected_q",
                "reference_q",
                "reference_visits",
                "reference_legal",
                "hold_q",
                "hold_visits",
                "ego_station_error_m",
                "ego_speed_error_mps",
                "opponent_station_error_m",
                "baseline_q",
                "tree_action",
                "comparison_samples",
                "candidate_policy_q",
                "tree_proposal_q",
                "legal_count",
                "legal_lines",
                "visited_lines",
                "evaluated_lines",
                "passing_prior_lines",
            ]
        )
        belief_stream = stack.enter_context((output / "beliefs.csv").open("w", newline=""))
        belief_writer = csv.writer(belief_stream)
        belief_writer.writerow(
            [
                "time_s",
                "car",
                "opponent",
                "station_m",
                "speed_mps",
                "lane_m",
                *[f"p_{line}" for line in range(options.planner.trajectories)],
            ]
        )
        frame, cpu_frame = 0.0, 0.0
        while not environment.done:
            began, cpu_began = time.perf_counter(), time.process_time()
            environment.step()
            frame += (time.perf_counter() - began) * 1000
            cpu_frame += (time.process_time() - cpu_began) * 1000
            if environment.steps % 2 == 0:
                timings.append(frame)
                cpu_timings.append(cpu_frame)
                frame, cpu_frame = 0.0, 0.0
            now = environment.steps / 120
            for index, racer in enumerate(environment.racers):
                driver = drivers[index]
                speeds[racer.name] = max(speeds[racer.name], racer.state.speed * 3.6)
                decision = driver.decision
                if decision is not None and driver.last_decision_time > last_logged[racer.name]:
                    reference = options.planner.trajectories if decision.eligible else 0
                    hold = driver.source + (options.planner.trajectories if decision.eligible else 0)
                    decision_writer.writerow(
                        [
                            driver.last_decision_time,
                            racer.name,
                            driver.source,
                            driver.target,
                            driver.mode,
                            decision.eligible,
                            decision.iterations,
                            decision.nodes,
                            decision.depth,
                            decision.seconds * 1000,
                            decision.values[decision.action],
                            decision.values[reference],
                            decision.visits[reference],
                            decision.legal[reference],
                            decision.values[hold],
                            decision.visits[hold],
                            *driver.model_error,
                            decision.baseline_value,
                            decision.tree_action,
                            decision.comparison_samples,
                            decision.policy_values[decision.action],
                            decision.values[decision.tree_action],
                            int(np.sum(decision.legal)),
                            " ".join(
                                str(int(action) % options.planner.trajectories)
                                for action in np.flatnonzero(decision.legal)
                            ),
                            " ".join(
                                str(int(action) % options.planner.trajectories)
                                for action in np.flatnonzero(decision.visits > 0)
                            ),
                            " ".join(
                                str(int(action) % options.planner.trajectories)
                                for action in np.flatnonzero(np.isfinite(decision.policy_values))
                            ),
                            " ".join(
                                str(int(action) % options.planner.trajectories)
                                for action in decision.passing_actions
                                if action >= 0
                            ),
                        ]
                    )
                    for name, belief in driver.beliefs.items():
                        belief_writer.writerow(
                            [
                                driver.last_decision_time,
                                racer.name,
                                name,
                                belief.station,
                                belief.speed,
                                belief.lane,
                                *belief.probabilities,
                            ]
                        )
                    decisions.append(decision.seconds * 1000)
                    last_logged[racer.name] = driver.last_decision_time
                if environment.steps % 8 == 1:
                    state = racer.state
                    race_writer.writerow(
                        [
                            now,
                            index,
                            driver.source,
                            driver.target,
                            state.station,
                            state.speed,
                            state.x,
                            state.y,
                            state.heading,
                            int(not racer.failure and not racer.finished),
                            1,
                            "",
                            driver.speed_cap * 3.6,
                            "eligible" if driver.mode else "",
                            min(
                                bank.sample(driver.source, state.station)[2],
                                bank.sample(driver.target, state.station)[2],
                            ),
                            driver.sample(state.station + state.speed * 0.08)[2],
                            driver.collision_limit,
                            driver.traffic_limit,
                            driver.tracking_excess,
                            driver.fraction(state.station),
                            driver.last_action.throttle,
                            driver.last_action.brake,
                            driver.last_action.steer,
                            (
                                driver.sample(state.station + 5)[2] ** 2
                                - driver.sample(state.station - 5)[2] ** 2
                            )
                            / 20,
                        ]
                    )
            for first, a in enumerate(environment.racers):
                for second in range(first + 1, len(environment.racers)):
                    b = environment.racers[second]
                    if a.failure or b.failure or a.finished or b.finished:
                        continue
                    gap = a.distance - b.distance - (first - second) * 7
                    sign = 1 if gap > 5 else -1 if gap < -5 else 0
                    if sign:
                        key = (first, second)
                        if key in order and order[key] != sign:
                            overtaker, passed = (a, b) if sign > 0 else (b, a)
                            events.append(
                                (
                                    now,
                                    overtaker.name,
                                    passed.name,
                                    overtaker.state.station,
                                    abs(gap),
                                    abs(overtaker.state.lane - passed.state.lane),
                                    abs(overtaker.state.yaw_rate) > 0.1,
                                )
                            )
                        order[key] = sign
        result = environment.result()
        (output / "results.json").write_text(result.model_dump_json(indent=2) + "\n")
        table_bytes = sum(
            array.nbytes
            for array in [
                bank.positions,
                bank.offsets,
                bank.speeds,
                bank.profiles,
                bank.curvature,
                bank.centre,
                bank.segments,
                bank.model_positions,
                bank.model_offsets,
                bank.model_speeds,
                bank.station_factors,
                bank.tracking_errors,
            ]
        )
        summary: dict[str, object] = {
            "algorithm": "POMCP with categorical intent beliefs and quantized position observations",
            "planner_library_sha256": drivers[0].planner.library_hash,
            "trajectories": options.planner.trajectories,
            "logical_actions": options.planner.trajectories * 2,
            "cars": options.cars,
            "laps": options.laps,
            "seed": options.seed,
            "grid_lines": lines,
            "decision_seconds": options.planner.decision_seconds,
            "horizon_seconds": options.planner.horizon_seconds,
            "planning_step_seconds": options.planner.planning_step_seconds,
            "iteration_limit": options.planner.iterations,
            "budget_ms": options.planner.budget_ms,
            "opponent_switch_rate": options.planner.opponent_switch_rate,
            "pass_reward": options.planner.pass_reward,
            "switch_cost": options.planner.switch_cost,
            "loss_penalty": options.planner.loss_penalty,
            "passing_prior": options.planner.passing_prior,
            "normal_speed_kmh": options.planner.normal_speed_kmh,
            "boost_speed_kmh": options.planner.boost_speed_kmh,
            "normal_speed_penalty_kmh": options.planner.normal_speed_penalty_kmh,
            "boost_distance_m": options.planner.boost_distance_m,
            "observations": "All active opponents' x/y positions only; speed and lane estimated from position history",
            "seconds": result.simulated_seconds,
            "setup_s": setup,
            "finished": sum(racer.finished for racer in result.racers),
            "all_stints_valid": all(
                racer.finished and len(racer.laps) == options.laps and all(lap.valid for lap in racer.laps)
                for racer in result.racers
            ),
            "failures": {racer.name: racer.failure for racer in result.racers if racer.failure},
            "clean_passes": len(events),
            "clean_corner_passes": sum(event[-1] for event in events),
            "first_pass_s": events[0][0] if events else None,
            "contacts": sum(racer.contact_count for racer in result.racers) // 2,
            "overlap_episodes": sum(racer.contact_count for racer in result.racers) // 2,
            "all_laps_valid": all(lap.valid for racer in result.racers for lap in racer.laps),
            "last_states": {
                racer.name: {
                    "x_m": racer.state.x,
                    "y_m": racer.state.y,
                    "heading": racer.state.heading,
                    "station_m": racer.state.station,
                    "speed_mps": racer.state.speed,
                    "source": drivers[index].source,
                    "target": drivers[index].target,
                    "last_decision_s": drivers[index].last_decision_time,
                }
                for index, racer in enumerate(environment.racers)
            },
            "lap_times_s": {racer.name: [lap.seconds for lap in racer.laps] for racer in result.racers},
            "maximum_speeds_kmh": speeds,
            "decisions": sum(driver.stats.decisions for driver in drivers),
            "switches": sum(driver.stats.switches for driver in drivers),
            "boost_decisions": sum(driver.stats.boost_decisions for driver in drivers),
            "shield_car_seconds": sum(driver.stats.shield_seconds for driver in drivers),
            "recovery_car_seconds": sum(driver.stats.recovery_seconds for driver in drivers),
            "max_tree_nodes": max(driver.stats.maximum_nodes for driver in drivers),
            "max_tree_depth": max(driver.stats.maximum_depth for driver in drivers),
            "mean_iterations": sum(driver.stats.iterations for driver in drivers)
            / max(1, sum(driver.stats.decisions for driver in drivers)),
            "decision_p99_ms": float(np.percentile(decisions or [0], 99)),
            "decision_max_ms": max(decisions or [0]),
            "tick_p99_ms": float(np.percentile(timings or [frame], 99)),
            "tick_max_ms": max(timings or [frame]),
            "tick_cpu_max_ms": max(cpu_timings or [cpu_frame]),
            "model_bytes": table_bytes,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "minimum_line_rms_m": bank.minimum_separation,
            "native_validated_trajectories": len(bank.validated_laps),
            "fastest_native_pushlap_s": float(bank.validated_laps.min()),
            "slowest_native_pushlap_s": float(bank.validated_laps.max()),
            "simulator": "Unchanged native vehicle physics, track limits and body-contact retirement",
        }
    with (output / "passes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["time_s", "overtaker", "passed", "station_m", "order_gap_m", "lateral_gap_m", "corner"]
        )
        writer.writerows(events)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cars", type=int, default=2)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=320)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--grid-lines", type=int, nargs="+")
    parser.add_argument("--trajectories", type=int, default=50)
    parser.add_argument("--horizon", type=float, default=6)
    parser.add_argument("--planning-step", type=float, default=0.1)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--budget-ms", type=float, default=0)
    parser.add_argument("--pass-reward", type=float, default=2)
    parser.add_argument("--opponent-switch-rate", type=float, default=0.15)
    parser.add_argument("--switch-cost", type=float, default=0.8)
    parser.add_argument("--loss-penalty", type=float, default=1)
    parser.add_argument("--normal-speed-kmh", type=float, default=320)
    parser.add_argument("--boost-speed-kmh", type=float, default=352)
    parser.add_argument("--boost-distance-m", type=float, default=500)
    parser.add_argument("--normal-speed-penalty-kmh", type=float, default=30)
    parser.add_argument("--passing-prior", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--synchronized", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "Build/online-mcts" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
    )
    args = vars(parser.parse_args())
    planner = {
        "trajectories": args.pop("trajectories"),
        "horizon_seconds": args.pop("horizon"),
        "planning_step_seconds": args.pop("planning_step"),
        "iterations": args.pop("iterations"),
        "budget_ms": args.pop("budget_ms"),
        "pass_reward": args.pop("pass_reward"),
        "opponent_switch_rate": args.pop("opponent_switch_rate"),
        "switch_cost": args.pop("switch_cost"),
        "loss_penalty": args.pop("loss_penalty"),
        "normal_speed_kmh": args.pop("normal_speed_kmh"),
        "boost_speed_kmh": args.pop("boost_speed_kmh"),
        "boost_distance_m": args.pop("boost_distance_m"),
        "normal_speed_penalty_kmh": args.pop("normal_speed_penalty_kmh"),
        "passing_prior": args.pop("passing_prior"),
        "planning": not args.pop("fixed"),
        "synchronized": args.pop("synchronized"),
    }
    try:
        run(RunOptions.model_validate({**args, "planner": planner}))
    except (ValueError, RuntimeError, ValidationError, OSError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
