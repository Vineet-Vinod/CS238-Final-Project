"""Contract checks for data collection before learning is introduced."""
from dataclasses import replace

from racing.algorithms.recurrent_overtake import Features, TacticalDriver
from racing.algorithms.recurrent_overtake.encounters import Scenario, baseline, manifest, run_encounter
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import RaceEnvironment
from racing.helpers.simulator import Simulator


def test_manifest_has_disjoint_splits_and_unseen_defender() -> None:
    scenarios = manifest()
    assert scenarios == manifest()
    train, evaluation = scenarios['train'], scenarios['evaluation']
    assert not {s.seed for s in train} & {s.seed for s in evaluation}
    assert not {s.station for s in train} & {s.station for s in evaluation}
    assert 'reactive' not in {s.defender for s in train}
    assert 'reactive' in {s.defender for s in evaluation}


def test_missing_opponent_does_not_retain_lane_history() -> None:
    with RaceEnvironment(RaceConfig(racers=(DriverConfig(name='one', algorithm='brake'),
                                            DriverConfig(name='two', algorithm='brake')))) as env, \
            Simulator(ROOT / 'Content/Data') as sim:
        driver = TacticalDriver(sim)
        features = Features()
        obs = env.observations()['one']
        features.encode(obs, driver)
        missing = features.encode(replace(obs, opponents=()), driver)
        assert missing[0] == 0
        assert all(missing[i] == 0 for i in (1, 2, 4, 6, 7, 8, 9))
        restored = features.encode(obs, driver)
        assert restored[7] == 0
        assert len(restored) == 22


def test_collector_is_deterministic_and_ends_episode() -> None:
    scenario = Scenario(238, 100, 30, 0.7, 'hold', seconds=1)
    first = run_encounter(scenario, baseline('follow', 238))
    second = run_encounter(scenario, baseline('follow', 238))
    assert first == second
    assert first.transitions
    assert first.transitions[-1].terminal
    assert all(not t.terminal for t in first.transitions[:-1])
    assert all(0 < t.duration <= 1 for t in first.transitions)
    assert not first.clean_pass
    assert not first.contact and not first.off_track
    assert first.failure == 'timeout'


def test_commitment_mask_and_abort_override() -> None:
    with RaceEnvironment(RaceConfig(racers=(DriverConfig(name='one', algorithm='brake'),))) as env, \
            Simulator(ROOT / 'Content/Data') as sim:
        driver = TacticalDriver(sim)
        observation = env.observations()['one']
        # Find actual track room for a passing action, rather than assuming one at the start gate.
        for station in range(0, 5800, 10):
            candidate = replace(observation, ego=replace(observation.ego, station=float(station)))
            mask = driver.mask(candidate)
            if mask[2]:
                observation = candidate
                break
        else:
            raise AssertionError('No usable left passing corridor')
        assert driver.select(2, observation) == 2
        assert driver.decision_mask(observation) == (False, False, True, False)
        assert driver.select(3, observation) == 2
        for station in range(0, 5800, 10):
            candidate = replace(observation, ego=replace(observation.ego, station=float(station)))
            if not driver.mask(candidate)[2]:
                driver.act(candidate)
                assert driver.tactic == 0
                assert driver.abort_count == 1
                break
        else:
            raise AssertionError('No blocked left corridor')
