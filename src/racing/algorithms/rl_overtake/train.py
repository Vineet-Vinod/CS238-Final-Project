import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from racing.algorithms.hill_climb import FollowingDriver
from racing.algorithms.rl_overtake import (
    ATTACKER_ACTIONS,
    DEFAULT_POLICY_PATH,
    DEFENDER_ACTIONS,
    DefenderOptions,
    Options,
    RLOvertakingDriver,
    StrategicDefenderDriver,
    TabularQPolicy,
    load_policy_bundle,
    save_policy_bundle,
)
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import RaceEnvironment
from racing.helpers.files import atomic_write
from racing.helpers.policy import load
from racing.helpers.simulator import Simulator


@dataclass
class BenchmarkMetrics:
    label: str
    defender: str
    episodes: int
    passes: int
    clean_passes: int
    contacts: int
    offtracks: int
    mean_gain_metres: float


def _line_offset(driver: RLOvertakingDriver, station: float) -> float:
    _, line = driver._room_and_line(station, 1.0)
    return line


def _warmup_on_line(environment: RaceEnvironment, attacker_driver: RLOvertakingDriver, steps: int = 420) -> float:
    """Bring both cars smoothly up to racing speed before starting tactical interaction."""
    defender_racer, attacker_racer = environment.racers
    lap_length = defender_racer.state.lap_length
    for racer in environment.racers:
        assert isinstance(racer.driver, FollowingDriver)
    for _ in range(steps):
        if environment.done or any(r.failure for r in environment.racers):
            break
        observations = environment.observations()
        # Explicit controls bypass tactical decisions for both policies and baselines.
        environment.step({r.name: FollowingDriver.act(r.driver, observations[r.name])
                          for r in environment.racers if isinstance(r.driver, FollowingDriver)})
    gap = (
        (defender_racer.state.station - attacker_racer.state.station + lap_length / 2) % lap_length
        - lap_length / 2
    )
    defender_racer.distance = 0.0
    attacker_racer.distance = 0.0
    for racer in environment.racers:
        racer.last_progress = 0.0
        racer.stalled_steps = 0
    return gap


def run_encounter(
    environment: RaceEnvironment,
    attacker_driver: RLOvertakingDriver,
    defender_driver: StrategicDefenderDriver,
    start_station: float,
    initial_gap: float,
    max_steps: int,
    train_attacker: bool,
    train_defender: bool,
    alpha: float,
    gamma: float,
) -> tuple[bool, bool, bool, float, float]:
    """Run one rolling head-to-head encounter and optionally perform Semi-MDP Q-updates."""
    environment.reset()
    defender_racer, attacker_racer = environment.racers
    defender_racer.driver = defender_driver
    attacker_racer.driver = attacker_driver

    lap_length = defender_racer.state.lap_length
    def_station = start_station % lap_length
    att_station = (start_station - initial_gap) % lap_length
    defender_racer.state = defender_racer.simulator.reset(def_station, _line_offset(attacker_driver, def_station))
    attacker_racer.state = attacker_racer.simulator.reset(att_station, _line_offset(attacker_driver, att_station))
    defender_racer.distance = 0.0
    attacker_racer.distance = 0.0

    # Warm up on racing line with safe following gap, then measure exact active starting gap
    attacker_driver.reset_episode(att_station, force_launched=False)
    defender_driver.reset_episode(def_station, force_launched=False)
    active_initial_gap = _warmup_on_line(environment, attacker_driver, steps=240)

    attacker_driver.reset_episode(attacker_racer.state.station, force_launched=True)
    defender_driver.reset_episode(defender_racer.state.station, force_launched=True)

    att_pending: tuple[str, int, float, float, int, bool] | None = None
    def_pending: tuple[str, int, float, float, int, bool] | None = None

    ever_offtrack = any(not r.state.on_track or r.state.invalid for r in environment.racers)
    pass_achieved = False
    total_att_reward = 0.0

    elapsed_steps = 0
    for step_idx in range(max_steps):
        if environment.done or any(r.failure or r.finished for r in environment.racers):
            break
        prev_att_counter = attacker_driver.decision_counter
        prev_def_counter = defender_driver.decision_counter

        environment.step()
        elapsed_steps = step_idx + 1

        att_off = not attacker_racer.state.on_track
        def_off = not defender_racer.state.on_track
        ever_offtrack |= att_off or def_off or attacker_racer.state.invalid or defender_racer.state.invalid

        att_prog = attacker_racer.distance
        def_prog = defender_racer.distance
        rel_gain = att_prog - def_prog
        gap = active_initial_gap - rel_gain

        if att_pending is not None and att_off:
            att_pending = (*att_pending[:5], True)
        if def_pending is not None and def_off:
            def_pending = (*def_pending[:5], True)

        if attacker_driver.decision_counter != prev_att_counter and attacker_driver.last_state_key is not None:
            new_key = attacker_driver.last_state_key
            if train_attacker and att_pending is not None:
                p_key, p_act, p_rel, p_prog, p_step, p_off = att_pending
                dt_units = max(1, round((step_idx - p_step) / attacker_driver.decision_steps))
                speed_bonus = -0.5 * (step_idx - p_step) / 120.0
                reward = (rel_gain - p_rel) + speed_bonus - (30.0 if p_off else 0.0)
                total_att_reward += reward
                attacker_driver.q_policy.update(
                    p_key,
                    p_act,
                    reward,
                    new_key,
                    attacker_driver.last_valid_actions,
                    alpha=alpha,
                    gamma=gamma,
                    steps=dt_units,
                )
            att_pending = (new_key, attacker_driver.current_action, rel_gain, att_prog, step_idx, att_off)

        if defender_driver.decision_counter != prev_def_counter and defender_driver.last_state_key is not None:
            d_key = defender_driver.last_state_key
            if train_defender and def_pending is not None:
                pk, pa, p_rel, p_prog, p_step, p_off = def_pending
                dt_units = max(1, round((step_idx - p_step) / 60))
                d_reward = (
                    -(rel_gain - p_rel)
                    + 0.04 * (def_prog - p_prog)
                    + (2.0 if gap > 0.0 else -10.0)
                    - (25.0 if p_off else 0.0)
                )
                defender_driver.q_policy.update(
                    pk, pa, d_reward, d_key, defender_driver.last_valid_actions, alpha=alpha, gamma=gamma, steps=dt_units
                )
            def_pending = (d_key, defender_driver.last_action, rel_gain, def_prog, step_idx, def_off)

        if (gap < -attacker_driver.merge_ahead
                and not any(r.failure or r.finished for r in environment.racers)):
            pass_achieved = True
            if train_attacker and att_pending is not None:
                p_key, p_act, p_rel, p_prog, p_step, p_off = att_pending
                dt_units = max(1, round((step_idx - p_step) / attacker_driver.decision_steps))
                reward = 100.0 + (rel_gain - p_rel) - 0.5 * (step_idx - p_step) / 120.0 - (100.0 if ever_offtrack else 0.0)
                total_att_reward += reward
                attacker_driver.q_policy.update(
                    p_key, p_act, reward, None, (), alpha=alpha, gamma=gamma, steps=dt_units
                )
                att_pending = None
            if train_defender and def_pending is not None:
                pk, pa, p_rel, _, _, p_off = def_pending
                d_reward = -35.0 - (rel_gain - p_rel) - (25.0 if p_off else 0.0)
                defender_driver.q_policy.update(pk, pa, d_reward, None, (), alpha=alpha, gamma=gamma, steps=1)
                def_pending = None
            break

    contact = (
        attacker_racer.contacts > 0
        or defender_racer.contacts > 0
        or attacker_racer.state.barrier_contact
        or defender_racer.state.barrier_contact
    )
    final_att_prog = attacker_racer.distance
    final_def_prog = defender_racer.distance
    final_rel_gain = final_att_prog - final_def_prog

    if train_attacker and att_pending is not None:
        p_key, p_act, p_rel, p_prog, p_step, p_off = att_pending
        terminal_pen = -150.0 if contact else (-100.0 if ever_offtrack else -20.0)
        reward = (final_rel_gain - p_rel) - 0.5 * max(0, elapsed_steps - p_step) / 120.0 + terminal_pen
        total_att_reward += reward
        attacker_driver.q_policy.update(p_key, p_act, reward, None, (), alpha=alpha, gamma=gamma, steps=1)

    if train_defender and def_pending is not None:
        pk, pa, p_rel, p_prog, _, p_off = def_pending
        d_pen = -70.0 if contact else (15.0 if not pass_achieved else -35.0)
        d_reward = -(final_rel_gain - p_rel) + 0.04 * (final_def_prog - p_prog) + d_pen - (25.0 if p_off else 0.0)
        defender_driver.q_policy.update(pk, pa, d_reward, None, (), alpha=alpha, gamma=gamma, steps=1)

    return pass_achieved, contact, ever_offtrack, final_rel_gain, total_att_reward


def evaluate_encounters(
    simulator: Simulator,
    policy_path: Path,
    defender_strategy: Literal["hold", "inside", "outside", "adaptive", "rl"],
    defender_pace: float = 0.89,
    use_heuristic_baseline: bool = False,
    untrained: bool = False,
) -> BenchmarkMetrics:
    from racing.algorithms.overtake import Options as HeuristicOptions
    from racing.algorithms.overtake import OvertakingDriver

    policy = load(ROOT / "Content/Data/silverstone.ffline", simulator)
    plan = simulator.plan()
    tuning = simulator.tuning()
    att_q, def_q = (
        (TabularQPolicy(len(ATTACKER_ACTIONS)), TabularQPolicy(len(DEFENDER_ACTIONS)))
        if untrained
        else load_policy_bundle(policy_path)
    )

    stations = (100.0, 720.0, 980.0, 1900.0, 2300.0, 3650.0, 3920.0, 5350.0)
    gaps = (18.0, 28.0)
    config = RaceConfig(
        racers=(DriverConfig(name="defender", algorithm="brake"), DriverConfig(name="attacker", algorithm="brake")),
        laps=5,
        seconds=105.0,
        telemetry=False,
    )

    passes = 0
    clean_passes = 0
    contacts = 0
    offtracks = 0
    gains: list[float] = []

    with RaceEnvironment(config) as environment:
        for st in stations:
            for gap0 in gaps:
                def_driver = StrategicDefenderDriver(
                    policy,
                    plan,
                    tuning,
                    DefenderOptions(pace=defender_pace, strategy=defender_strategy, warmup_laps=0, policy_path=policy_path),
                    q_policy=def_q,
                )
                rl_helper = RLOvertakingDriver(
                    policy,
                    plan,
                    tuning,
                    Options(warmup_laps=0, policy_path=policy_path),
                    q_policy=att_q,
                )
                if use_heuristic_baseline:
                    environment.reset()
                    def_racer, att_racer = environment.racers
                    def_racer.driver = def_driver
                    heur_driver = OvertakingDriver(policy, plan, tuning, HeuristicOptions(warmup_laps=0))
                    att_racer.driver = heur_driver
                    lap_len = def_racer.state.lap_length
                    ds = st % lap_len
                    as_ = (st - gap0) % lap_len
                    def_racer.state = def_racer.simulator.reset(ds, _line_offset(rl_helper, ds))
                    att_racer.state = att_racer.simulator.reset(as_, _line_offset(rl_helper, as_))
                    def_racer.distance = 0.0
                    att_racer.distance = 0.0
                    def_driver.reset_episode(ds, force_launched=False)
                    active_gap0 = _warmup_on_line(environment, rl_helper, steps=240)
                    def_driver.reset_episode(def_racer.state.station, force_launched=True)
                    heur_driver.warmup_laps = 0
                    off = any(not r.state.on_track or r.state.invalid for r in environment.racers)
                    passed = False
                    for _ in range(120 * 75):
                        if environment.done or any(r.failure or r.finished for r in environment.racers):
                            break
                        environment.step()
                        off |= any(not r.state.on_track or r.state.invalid for r in environment.racers)
                        rel = att_racer.distance - def_racer.distance
                        if (active_gap0 - rel < -9.0
                                and not any(r.failure or r.finished for r in environment.racers)):
                            passed = True
                            break
                    contact = any(r.contacts > 0 or r.state.barrier_contact for r in environment.racers)
                    gain = att_racer.distance - def_racer.distance
                else:
                    passed, contact, off, gain, _ = run_encounter(
                        environment,
                        rl_helper,
                        def_driver,
                        start_station=st,
                        initial_gap=gap0,
                        max_steps=120 * 75,
                        train_attacker=False,
                        train_defender=False,
                        alpha=0.0,
                        gamma=0.99,
                    )
                passes += int(passed)
                clean_passes += int(passed and not contact and not off)
                contacts += int(contact)
                offtracks += int(off)
                gains.append(gain)

    label = "heuristic_overtake" if use_heuristic_baseline else ("untrained" if untrained else "rl_overtake")
    return BenchmarkMetrics(
        label=label,
        defender=defender_strategy,
        episodes=len(gains),
        passes=passes,
        clean_passes=clean_passes,
        contacts=contacts,
        offtracks=offtracks,
        mean_gain_metres=sum(gains) / max(1, len(gains)),
    )


def train(
    episodes: int = 240,
    co_train_episodes: int = 120,
    seed: int = 42,
    output: Path = ROOT / "Build/racing/rl_overtake",
    export_policy: Path | None = None,
    initial_policy: Path | None = None,
) -> tuple[TabularQPolicy, TabularQPolicy]:
    if episodes < 0 or co_train_episodes < 0:
        raise ValueError("Episode counts must be nonnegative")
    output.resolve().relative_to(ROOT / "Build")
    output.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    attacker_q, defender_q = (
        load_policy_bundle(initial_policy) if initial_policy is not None else
        (TabularQPolicy(len(ATTACKER_ACTIONS)), TabularQPolicy(len(DEFENDER_ACTIONS)))
    )
    attacker_q.record_updates = True
    defender_q.record_updates = True

    started = time.perf_counter()
    history: list[dict[str, JsonValue]] = []

    with Simulator(ROOT / "Content/Data") as simulator:
        policy = load(ROOT / "Content/Data/silverstone.ffline", simulator)
        plan = simulator.plan()
        tuning = simulator.tuning()

        config = RaceConfig(
            racers=(DriverConfig(name="defender", algorithm="brake"), DriverConfig(name="attacker", algorithm="brake")),
            laps=5,
            seconds=105.0,
            telemetry=False,
        )
        paces = (0.88, 0.89, 0.90)

        with RaceEnvironment(config) as environment:
            for ep in range(episodes):
                frac = ep / max(1, episodes - 1)
                epsilon = max(0.05, 0.50 * (1.0 - frac))
                alpha = max(0.10, 0.30 * (1.0 - 0.60 * frac))
                mode: Literal["hold"] = "hold"
                def_pace = rng.choice(paces)
                start_st = rng.uniform(0.0, policy.lap_length)
                gap0 = rng.uniform(14.0, 32.0)

                att_driver = RLOvertakingDriver(policy, plan, tuning, Options(warmup_laps=0), q_policy=attacker_q)
                att_driver.epsilon = epsilon
                att_driver.rng = rng
                def_driver = StrategicDefenderDriver(
                    policy, plan, tuning, DefenderOptions(pace=def_pace, strategy=mode, warmup_laps=0), q_policy=defender_q
                )

                passed, contact, off, gain, ep_rew = run_encounter(
                    environment,
                    att_driver,
                    def_driver,
                    start_station=start_st,
                    initial_gap=gap0,
                    max_steps=120 * 65,
                    train_attacker=True,
                    train_defender=False,
                    alpha=alpha,
                    gamma=0.99,
                )
                attacker_q.replay_episode(alpha, 0.99)
                defender_q.replay_episode(alpha, 0.99)
                history.append(
                    {
                        "phase": "attacker",
                        "episode": ep,
                        "defender": mode,
                        "passed": passed,
                        "contact": contact,
                        "offtrack": off,
                        "gain_m": round(gain, 3),
                        "reward": round(ep_rew, 3),
                    }
                )

                if (ep + 1) % 25 == 0:
                    print(f"attacker episodes={ep + 1}/{episodes}", flush=True)
                    save_policy_bundle(output / "checkpoint.json", attacker_q, defender_q)

            save_policy_bundle(output / "attacker_policy.json", attacker_q, defender_q)

            for ep in range(co_train_episodes):
                frac = ep / max(1, co_train_episodes - 1)
                def_eps = max(0.05, 0.40 * (1.0 - frac))
                alpha = max(0.08, 0.22 * (1.0 - 0.5 * frac))
                def_pace = rng.choice((0.88, 0.89, 0.90))
                start_st = rng.uniform(0.0, policy.lap_length)
                gap0 = rng.uniform(15.0, 32.0)

                att_driver = RLOvertakingDriver(policy, plan, tuning, Options(warmup_laps=0), q_policy=attacker_q)
                att_driver.epsilon = 0.0
                att_driver.rng = rng

                use_rl_def = True
                strat: Literal["rl"] = "rl"
                def_driver = StrategicDefenderDriver(
                    policy, plan, tuning, DefenderOptions(pace=def_pace, strategy=strat, warmup_laps=0), q_policy=defender_q
                )
                def_driver.epsilon = def_eps if use_rl_def else 0.0
                def_driver.rng = rng

                passed, contact, off, gain, ep_rew = run_encounter(
                    environment,
                    att_driver,
                    def_driver,
                    start_station=start_st,
                    initial_gap=gap0,
                    max_steps=120 * 65,
                    train_attacker=False,
                    train_defender=use_rl_def,
                    alpha=alpha,
                    gamma=0.99,
                )
                attacker_q.replay_episode(alpha, 0.99)
                defender_q.replay_episode(alpha, 0.99)
                history.append(
                    {
                        "phase": "defender",
                        "episode": ep,
                        "defender": strat,
                        "passed": passed,
                        "contact": contact,
                        "offtrack": off,
                        "gain_m": round(gain, 3),
                        "reward": round(ep_rew, 3),
                    }
                )

                if (ep + 1) % 25 == 0:
                    print(f"defender episodes={ep + 1}/{co_train_episodes}", flush=True)
                    save_policy_bundle(output / "checkpoint.json", attacker_q, defender_q)

    metadata: dict[str, JsonValue] = {
        "algorithm": "semi_mdp_tabular_q_learning",
        "state_version": 2,
        "replay_sweeps": 4,
        "defender_training": "frozen_attacker",
        "seed": seed,
        "initial_policy": str(initial_policy) if initial_policy is not None else None,
        "attacker_episodes": episodes,
        "co_train_episodes": co_train_episodes,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "attacker_states": len(attacker_q.table),
        "defender_states": len(defender_q.table),
        "attacker_actions": list(ATTACKER_ACTIONS),
        "defender_actions": list(DEFENDER_ACTIONS),
    }

    trained_path = output / "policy.json"
    save_policy_bundle(trained_path, attacker_q, defender_q, metadata=metadata)
    atomic_write(output / "history.json", json.dumps(history, indent=2) + "\n")
    if export_policy is not None:
        save_policy_bundle(export_policy, attacker_q, defender_q, metadata=metadata)
    return attacker_q, defender_q


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and benchmark Semi-MDP RL overtaking and defending policies")
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--co-train-episodes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "Build/racing/rl_overtake")
    parser.add_argument("--initial-policy", type=Path, help="Resume learning from an existing policy bundle")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--policy", type=Path, help="Policy to benchmark with --evaluate-only")
    parser.add_argument("--export-default", action="store_true", help="Update the packaged default policy.json")
    args = parser.parse_args()

    export_path = DEFAULT_POLICY_PATH if args.export_default else None
    if not args.evaluate_only:
        train(
            episodes=args.episodes,
            co_train_episodes=args.co_train_episodes,
            seed=args.seed,
            output=args.output,
            export_policy=export_path,
            initial_policy=args.initial_policy,
        )
    args.output.resolve().relative_to(ROOT / "Build")
    args.output.mkdir(parents=True, exist_ok=True)
    policy_file = args.policy or export_path or (args.output / "policy.json")
    if not policy_file.is_file():
        parser.error(f"Policy does not exist: {policy_file}")

    with Simulator(ROOT / "Content/Data") as simulator:
        summaries: list[BenchmarkMetrics] = []
        strategies: tuple[Literal["hold", "inside", "outside", "adaptive", "rl"], ...] = (
            "hold",
            "inside",
            "outside",
            "adaptive",
            "rl",
        )
        summaries.append(evaluate_encounters(simulator, policy_file, "hold", untrained=True))
        print(f"untrained: {summaries[-1]}", flush=True)
        for strat in strategies:
            base_m = evaluate_encounters(simulator, policy_file, strat, use_heuristic_baseline=True)
            rl_m = evaluate_encounters(simulator, policy_file, strat, use_heuristic_baseline=False)
            summaries.extend((base_m, rl_m))
            print(
                f"defender={strat:8s} | "
                f"heuristic: clean_pass={base_m.clean_passes:2d}/{base_m.episodes} contacts={base_m.contacts:2d} gain={base_m.mean_gain_metres:+6.1f}m | "
                f"RL: clean_pass={rl_m.clean_passes:2d}/{rl_m.episodes} contacts={rl_m.contacts:2d} gain={rl_m.mean_gain_metres:+6.1f}m",
                flush=True,
            )
        atomic_write(
            args.output / "benchmark.json",
            json.dumps([m.__dict__ for m in summaries], indent=2) + "\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
