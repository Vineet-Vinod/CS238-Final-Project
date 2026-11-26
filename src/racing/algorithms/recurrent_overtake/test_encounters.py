"""Contract checks for data collection before learning is introduced."""
from dataclasses import replace
from itertools import pairwise

from racing.algorithms.recurrent_overtake import Features, TacticalDriver
from racing.algorithms.recurrent_overtake.encounters import (
    Scenario,
    Selector,
    baseline,
    manifest,
    run_encounter,
)
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import RaceEnvironment
from racing.helpers.racing_dataclasses import Observation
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
    with RaceEnvironment(RaceConfig(racers=(DriverConfig(name='one', algorithm='brake'),
                                            DriverConfig(name='two', algorithm='brake')))) as env, \
            Simulator(ROOT / 'Content/Data') as sim:
        driver = TacticalDriver(sim)
        observation = env.observations()['two']

        def at_station(station: int) -> Observation:
            return replace(observation, ego=replace(observation.ego, station=float(station)),
                           opponents=(replace(observation.opponents[0], state=replace(
                               observation.opponents[0].state, station=float(station + 30))),))

        # Find actual track room for a passing action, rather than assuming one at the start gate.
        for station in range(0, 5800, 10):
            candidate = at_station(station)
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
            candidate = at_station(station)
            if not driver.mask(candidate)[2]:
                driver.act(candidate)
                assert driver.tactic == 0
                assert driver.abort_count == 1
                break
        else:
            raise AssertionError('No blocked left corridor')


def test_spatial_path_has_smooth_endpoints_across_lap_boundary() -> None:
    with RaceEnvironment(RaceConfig(racers=(DriverConfig(name='one', algorithm='brake'),))) as env, \
            Simulator(ROOT / 'Content/Data') as sim:
        driver = TacticalDriver(sim)
        observation = env.observations()['one']
        station = observation.ego.lap_length - 10
        observation = replace(observation, ego=replace(observation.ego, station=station, speed=60.0))
        driver.plan_target(2.8, observation)
        length = driver._path_length
        assert driver.path_offset(station) == 0
        assert abs(driver.path_offset((station + length) % observation.ego.lap_length) - 2.8) < 1e-9
        for boundary in (station, station + length):
            assert abs(driver.path_offset(boundary + .01) - driver.path_offset(boundary - .01)) < 1e-6
        offsets = [driver.path_offset(station + length * i / 100) for i in range(101)]
        assert all(a <= b + 1e-9 for a, b in pairwise(offsets))


def test_no_opponent_disables_passes_and_does_not_swerve() -> None:
    with RaceEnvironment(RaceConfig(racers=(DriverConfig(name='one', algorithm='brake'),))) as env, \
            Simulator(ROOT / 'Content/Data') as sim:
        driver = TacticalDriver(sim)
        observation = env.observations()['one']
        assert driver.mask(observation) == (True, True, False, False)
        assert driver.select(2, observation) == 0
        driver.act(observation)
        assert driver.offset == 0


def test_merge_waits_for_longitudinal_clearance() -> None:
    with RaceEnvironment(RaceConfig(racers=(DriverConfig(name='one', algorithm='brake'),
                                            DriverConfig(name='two', algorithm='brake')))) as env, \
            Simulator(ROOT / 'Content/Data') as sim:
        driver = TacticalDriver(sim)
        observation = env.observations()['one']
        other = replace(observation.opponents[0], state=replace(observation.opponents[0].state,
                                                               station=observation.ego.station))
        driver.offset = driver._path_origin = driver._path_end = 3.0
        driver.merging = True
        observation = replace(observation, opponents=(other,))
        driver.act(observation)
        assert driver._path_end == 3.0
        cleared = replace(other, state=replace(other.state, station=observation.ego.station - 12))
        driver.act(replace(observation, opponents=(cleared,)))
        assert driver._path_end == 0.0
        assert driver.offset == 3.0  # The return path starts smoothly rather than jumping lanes.


def test_three_car_target_and_passing_corridor() -> None:
    from racing.helpers.racing_dataclasses import Opponent

    with RaceEnvironment(RaceConfig(racers=tuple(DriverConfig(name=name, algorithm='brake')
                                                 for name in ('ego', 'red', 'blue')))) as env:
        ego, red_racer, blue_racer = env.racers
        driver = TacticalDriver(ego.simulator)
        state = env.observations()['ego'].ego
        for station in range(0, 5800, 10):
            car = replace(state, station=float(station), lane=driver.reference_lane(station), speed=50)
            blue = Opponent('blue', replace(car, station=station + 25,
                                            lane=driver.reference_lane(station + 25)))
            clear = Observation(0, 1 / 120, car, (blue,), ())
            if driver.mask(clear)[2]:
                break
        else:
            raise AssertionError('No left lane available for the control case')

        # The environment supplies this ordering for actual cars reset onto the track.
        ego.state = ego.simulator.reset(station, car.lane)
        red_racer.state = red_racer.simulator.reset(station - 0.5, car.lane + 3.2)
        blue_racer.state = blue_racer.simulator.reset(station + 25, blue.state.lane)
        native_traffic = env.observations()['ego']
        assert tuple(o.name for o in native_traffic.opponents) == ('red', 'blue')
        _, native_blue = native_traffic.opponents
        assert driver.refresh_target(native_traffic) == native_blue
        assert not driver.mask(native_traffic)[2]

        # Red appears first in the observation, but is alongside rather than ahead.
        red = Opponent('red', replace(car, lane=car.lane + 3.2))
        traffic = replace(clear, opponents=(red, blue))
        assert driver.refresh_target(traffic) == blue
        assert Features().encode(traffic, driver)[1] == .25
        assert not driver.mask(traffic)[2]

        closing_red = replace(red, state=replace(red.state, station=station - 14, speed=58))
        assert not driver.mask(replace(traffic, opponents=(closing_red, blue)))[2]
        assert driver.select(2, clear) == 2
        overlapping_blue = replace(blue, state=replace(blue.state, station=station - 1))
        ahead_red = replace(red, state=replace(red.state, station=station + 2))
        overlap = replace(traffic, opponents=(ahead_red, overlapping_blue))
        assert driver.refresh_target(overlap) == overlapping_blue
        assert driver.separation(overlap) == -1
        lost = replace(overlap, opponents=(ahead_red,))
        assert driver.refresh_target(lost) is None
        driver.act(lost)
        assert driver.diagnostics.get('abort_target_lost') == 1
        assert not driver.pass_merged


def test_wraparound_target_and_lane_history_reset() -> None:
    from racing.helpers.racing_dataclasses import Opponent

    with Simulator(ROOT / 'Content/Data') as sim:
        driver = TacticalDriver(sim)
        ego = sim.reset(5888)
        behind = Opponent('behind', replace(ego, station=5886))
        blue = Opponent('blue', replace(ego, station=2, lane=3))
        red = Opponent('red', replace(ego, station=8, lane=0))
        obs = Observation(0, 1 / 120, ego, (red, behind, blue), ())
        encoder = Features()
        assert driver.separation(obs) == 5
        assert encoder.encode(obs, driver)[7] == 0 and encoder.reset
        blue = replace(blue, state=replace(blue.state, lane=5))
        assert encoder.encode(replace(obs, opponents=(red, blue)), driver)[7] != 0
        assert not encoder.reset
        assert encoder.encode(replace(obs, opponents=(red, behind)), driver)[7] == 0
        assert encoder.reset
        assert driver.target_id == 'red'


def test_pattern_cue_and_forced_opposite_preferences() -> None:
    from racing.algorithms.recurrent_overtake.patterns import Pattern, run_pattern

    pattern = Pattern(740000, 740000, 5419.146, 16.428, .685, 2, False, 2.821, 1.922, 1.088, 18, .181)
    closed = replace(pattern, closes=True)

    def force(tactic: int) -> Selector:
        return lambda observation, mask: tactic if mask[tactic] else 0

    open_pass = run_pattern(pattern, force(2))
    closed_pass = run_pattern(closed, force(2))
    closed_wait = run_pattern(closed, force(0))
    first, second = open_pass.transitions[-1], closed_pass.transitions[-1]
    assert first.mask == second.mask == (True, True, True, False)
    assert first.action == second.action == 2
    assert open_pass.clean_pass and not closed_pass.clean_pass
    assert not closed_wait.contact and not closed_wait.off_track
    assert first.reward > 0 and second.reward < closed_wait.transitions[-1].reward
    assert max(abs(a - b) for a, b in zip(first.observation, second.observation, strict=True)) < .03
    assert max(abs(a.observation[6] - b.observation[6])
               for a, b in zip(open_pass.transitions[:-1], closed_pass.transitions[:-1], strict=True)) > .05
