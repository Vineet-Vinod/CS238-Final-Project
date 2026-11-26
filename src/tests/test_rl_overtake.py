import random
from dataclasses import replace
from pathlib import Path

from racing.algorithms.rl_overtake import (
    RLOvertakingDriver,
    StrategicDefenderDriver,
    TabularQPolicy,
    load_policy_bundle,
    race_config,
    save_policy_bundle,
)
from racing.helpers.config import DriverConfig, RaceConfig
from racing.helpers.environment import RaceEnvironment
from racing.helpers.racing_dataclasses import Opponent


def test_tabular_q_policy_learns_and_persists(tmp_path: Path) -> None:
    policy = TabularQPolicy(num_actions=4)
    policy.update("s0", action=1, reward=-1.0, next_state_key="s1", next_valid_actions=(2,), alpha=0.5, gamma=0.9)
    policy.update("s1", action=2, reward=20.0, next_state_key=None, next_valid_actions=(), alpha=1.0, gamma=0.9)
    # Second Bellman backup propagates s1's high value back to (s0, action=1)
    policy.update("s0", action=1, reward=-1.0, next_state_key="s1", next_valid_actions=(2,), alpha=1.0, gamma=0.9)

    assert policy.select("s0", valid_actions=(0, 1, 2, 3)) == 1
    assert policy.select("s0", valid_actions=(0, 3)) in (0, 3)
    assert policy.select("s0", valid_actions=(2,), epsilon=1.0, rng=random.Random(0)) == 2

    defender = TabularQPolicy(num_actions=3)
    defender.update("d0", action=2, reward=5.0, next_state_key=None, next_valid_actions=(), alpha=1.0)
    bundle_path = tmp_path / "bundle.json"
    save_policy_bundle(bundle_path, policy, defender, metadata={"seed": 7})
    loaded_att, loaded_def = load_policy_bundle(bundle_path)
    assert loaded_att.select("s0", (0, 1, 2, 3)) == 1
    assert loaded_def.select("d0", (0, 1, 2)) == 2


def test_strategic_defender_blocks_behind_and_holds_when_overlapped() -> None:
    config = RaceConfig(
        racers=(
            DriverConfig(
                name="defender",
                algorithm="racing.algorithms.rl_overtake:make_defender",
                parameters={"strategy": "adaptive", "warmup_laps": 0},
            ),
            DriverConfig(name="attacker", algorithm="racing.algorithms.rl_overtake:make_driver"),
        )
    )
    with RaceEnvironment(config) as environment:
        defender_racer, attacker_racer = environment.racers
        assert isinstance(defender_racer.driver, StrategicDefenderDriver)
        defender_racer.state = defender_racer.simulator.reset(1200.0, defender_racer.driver._room_and_line(1200.0, 1.0)[1])
        attacker_racer.state = attacker_racer.simulator.reset(1178.0, defender_racer.driver._room_and_line(1178.0, 1.0)[1] - 1.5)

        obs = environment.observations()["defender"]
        defender_racer.driver.act(obs)
        committed_offset = defender_racer.driver.target_offset
        assert abs(committed_offset) > 0.5

        # Place opponent side-by-side (3m behind -> overlapped) on the opposite side; defender must not swerve
        side_by_side = replace(
            attacker_racer.state,
            station=1197.0,
            lane=defender_racer.state.lane + 3.0,
        )
        overlapped_obs = replace(obs, opponents=(Opponent("attacker", side_by_side),))
        defender_racer.driver.last_decision_station = None
        defender_racer.driver.act(overlapped_obs)
        assert defender_racer.driver.target_offset == committed_offset


def test_rl_overtaking_driver_passes_passive_defender_cleanly() -> None:
    with RaceEnvironment(race_config()) as environment:
        defender, overtaker = environment.racers
        assert isinstance(defender.driver, StrategicDefenderDriver)
        assert isinstance(overtaker.driver, RLOvertakingDriver)
        lap_length = defender.state.lap_length
        initial_gap = (defender.state.station - overtaker.state.station + lap_length / 2) % lap_length - lap_length / 2
        passed_while_active = False

        while not environment.done:
            environment.step()
            gap = initial_gap + defender.distance - overtaker.distance
            passed_while_active |= gap < -9.0 and not defender.finished and not defender.failure

        result = environment.result()

    assert passed_while_active
    assert overtaker.driver.completed_passes >= 1
    assert result.racers[1].elapsed_seconds < result.racers[0].elapsed_seconds
    assert all(racer.finished and len(racer.laps) == 3 for racer in result.racers)
    assert all(lap.valid for racer in result.racers for lap in racer.laps)
    assert all(racer.contact_count == 0 for racer in result.racers)


def test_option_backup_discounts_by_duration_and_masks_actions() -> None:
    policy = TabularQPolicy(4, {"next": [1000.0, 8.0, 4.0, 0.0]})
    policy.update("start", 2, 3.0, "next", (1, 2), alpha=1.0, gamma=0.5, steps=3)
    assert policy.values("start")[2] == 4.0
    policy.update("start", 2, -80.0, None, (), alpha=1.0)
    assert policy.values("start")[2] == -80.0


def test_encounter_warmup_does_not_make_tactical_decisions() -> None:
    from racing.algorithms.rl_overtake.train import _warmup_on_line

    with RaceEnvironment(race_config()) as environment:
        defender, attacker = environment.racers
        assert isinstance(attacker.driver, RLOvertakingDriver)
        assert isinstance(defender.driver, StrategicDefenderDriver)
        attacker.driver.warmup_laps = 0
        defender.driver.warmup_laps = 0
        _warmup_on_line(environment, attacker.driver, steps=240)
        assert attacker.driver.decision_counter == 0
        assert defender.driver.decision_counter == 0
        assert all(r.distance == r.last_progress == 0 for r in environment.racers)


def test_backward_replay_propagates_sparse_pass_reward() -> None:
    policy = TabularQPolicy(2)
    policy.record_updates = True
    policy.update("approach", 0, -1, "pass", (1,), alpha=1, gamma=0.9)
    policy.update("pass", 1, 100, None, (), alpha=1, gamma=0.9)
    policy.replay_episode(alpha=1, gamma=0.9)
    assert policy.values("approach")[0] == 89
    assert policy.transitions == []
    assert policy.record_updates


def test_evaluation_does_not_insert_unseen_states() -> None:
    policy = TabularQPolicy(4)
    assert policy.select("unseen", (0, 2)) == 0
    assert policy.table == {}


def test_defender_training_keeps_attacker_frozen(tmp_path: Path) -> None:
    from racing.algorithms.rl_overtake import DEFAULT_POLICY_PATH
    from racing.algorithms.rl_overtake.train import train

    before, _ = load_policy_bundle(DEFAULT_POLICY_PATH)
    after, _ = train(episodes=0, co_train_episodes=1, seed=42,
                     output=tmp_path / "training", initial_policy=DEFAULT_POLICY_PATH)
    assert after.table == before.table


def test_learned_defender_completes_race_without_contact_or_invalid_laps() -> None:
    config = race_config()
    defender = config.racers[0].model_copy(update={"parameters": {"pace": 0.89, "strategy": "rl"}})
    with RaceEnvironment(config.model_copy(update={"racers": (defender, config.racers[1])})) as environment:
        while not environment.done:
            environment.step()
        result = environment.result()
    assert result.racers[0].elapsed_seconds < result.racers[1].elapsed_seconds
    assert all(r.finished and r.contact_count == 0 for r in result.racers)
    assert all(lap.valid for r in result.racers for lap in r.laps)
