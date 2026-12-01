from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from racing.algorithms.discrete_trajectories import DiscreteDriver, Options, blend, collision_risk, lookup
from racing.algorithms.discrete_trajectories.bank import DISCOUNT_SECONDS, STRIDE, build_bank, solve
from racing.algorithms.discrete_trajectories.discrete_trajectories_dataclasses import Belief, TrajectoryBank
from racing.algorithms.discrete_trajectories.experiment import RunOptions, run
from racing.helpers.config import ROOT, DriverConfig, RaceConfig, RaceResult
from racing.helpers.environment import RaceEnvironment
from racing.helpers.policy import load
from racing.helpers.racing_dataclasses import Observation
from racing.helpers.simulator import Simulator


@pytest.fixture(scope="module")
def bank() -> TrajectoryBank:
    return build_bank(ROOT / "Content/Data/silverstone.ffline", ROOT / "Content/Data", 100, 0.01, 1200)


@pytest.fixture(scope="module")
def observation() -> Observation:
    config = RaceConfig(
        racers=(DriverConfig(name="ego", algorithm="brake"), DriverConfig(name="other", algorithm="brake"))
    )
    with RaceEnvironment(config) as environment:
        return environment.observations()["ego"]


def test_bank_has_100_distinct_fast_bounded_paths(bank: TrajectoryBank) -> None:
    assert bank.offsets.shape == (100, 768)
    for first in range(100):
        for second in range(first):
            assert np.sqrt(np.mean((bank.offsets[first] - bank.offsets[second]) ** 2)) >= 0.30
    assert np.all(np.isfinite(bank.speeds)) and np.all(bank.speeds > 0)
    assert np.all(bank.offsets <= np.array([node.left for node in bank.policy.nodes]))
    assert np.all(bank.offsets >= -np.array([node.right for node in bank.policy.nodes]))
    assert np.max(bank.profile_laps) <= np.min(bank.profile_laps) * 1.30
    assert bank.residual <= 0.01
    assert np.all(bank.validated_laps <= bank.validated_laps[0] * 1.10)
    with pytest.raises(ValueError):
        bank.values[0, 0] = 0


def test_saved_qualifying_profile_is_preserved(bank: TrajectoryBank) -> None:
    with Simulator(ROOT / "Content/Data") as simulator:
        load(ROOT / "Content/Data/silverstone.ffline", simulator)
        plan = np.array(simulator.plan(), dtype=np.float64)
    assert np.array_equal(bank.positions[0], plan[:, :2])
    assert np.array_equal(bank.speeds[0], plan[:, 2])
    assert bank.profile_laps[0] == pytest.approx(79.16, abs=0.05)
    assert bank.validated_laps[0] == pytest.approx(81.503, abs=0.05)


def test_value_iteration_matches_constant_speed_solution_and_refuses_early_exit() -> None:
    offsets = np.zeros((4, 64), dtype=np.float64)
    speeds = np.full_like(offsets, 30)
    values, _, _, residual = solve(offsets, speeds, 640, 0.00001, 1200)
    distance = 640 * STRIDE / 64
    seconds = distance / 30
    discount = np.exp(-seconds / DISCOUNT_SECONDS)
    expected = (distance * 0.04 - seconds * 0.2) / (1 - discount)
    assert np.max(np.abs(values - expected)) <= 0.00001 / (1 - discount)
    assert residual <= 0.00001
    with pytest.raises(RuntimeError, match="did not converge"):
        solve(offsets, speeds, 640, 0.00001, 1)


@given(st.floats(min_value=-2, max_value=2), st.floats(min_value=-2, max_value=2))
def test_blend_is_bounded_monotone(first: float, second: float) -> None:
    lower, upper = sorted((first, second))
    assert 0 <= blend(lower) <= 1
    assert 0 <= blend(upper) <= 1
    assert blend(lower) <= blend(upper) + 1e-12


def test_beliefs_use_observations_and_grow_uncertain_when_missing(
    bank: TrajectoryBank, observation: Observation
) -> None:
    blind = DiscreteDriver(bank, Options(dropout=1), seed=7)
    blind.update_beliefs(observation)
    assert not blind.beliefs
    driver = DiscreteDriver(bank, Options(dropout=0), seed=7)
    opponent = replace(observation.opponents[0], state=replace(observation.opponents[0].state, speed=20))
    driver.update_beliefs(replace(observation, time=1, opponents=(opponent,)))
    belief = driver.beliefs[opponent.name]
    before = belief.probabilities.copy()
    variance = belief.variance
    station, speed = belief.station, belief.speed
    driver.update_beliefs(replace(observation, time=3, opponents=()))
    assert belief.station == pytest.approx(station + speed * 2)
    assert belief.variance > variance
    assert np.sum(belief.probabilities) == pytest.approx(1)
    assert np.sum((belief.probabilities - 0.01) ** 2) < np.sum((before - 0.01) ** 2)


def test_transition_starts_at_source_and_finishes_at_target(bank: TrajectoryBank) -> None:
    driver = DiscreteDriver(bank, Options(), seed=7)
    driver.source = 0
    driver.target = 10
    driver.switch_start = 500
    driver.switch_length = 80
    driver.progress = 500
    driver.last_station = 500
    assert driver.path(500) == pytest.approx(bank.sample(0, 500)[:2])
    assert driver.path(580) == pytest.approx(bank.sample(10, 580)[:2])
    assert abs(blend(0.0001)) < 0.000000001
    assert abs(1 - blend(0.9999)) < 0.000000001


@pytest.mark.parametrize("leader_scale", [0.55, 1.0])
def test_leader_yields_gradually_and_recovers_after_pass(
    bank: TrajectoryBank, observation: Observation, leader_scale: float
) -> None:
    driver = DiscreteDriver(bank, Options(leader_scale=leader_scale), seed=7)
    car = replace(observation.ego, station=1000, speed=30)
    observation = replace(observation, ego=car, time=10)
    belief = Belief(np.full(100, 0.01), 960, 32, car.lane)
    driver.beliefs["other"] = belief
    driver.update_pace(observation, 0.2)
    if leader_scale == 1:
        assert driver.yield_to is None
        assert driver.pace == driver.options.pace
        return
    assert driver.yield_to == "other"
    assert driver.pace == pytest.approx(driver.options.pace - 0.02)
    for step in range(1, 31):
        driver.update_pace(replace(observation, time=10 + step * 0.2), 0.2)
    assert driver.pace == pytest.approx(driver.options.pace * leader_scale)
    belief.station = 1013
    driver.update_pace(replace(observation, time=16.2), 0.2)
    assert driver.yield_to is None
    assert driver.pace == pytest.approx(driver.options.pace * leader_scale + 0.016)
    # The newly leading car must clear the previous leader before yielding itself.
    belief.station = 993
    driver.yield_cooldown = 0
    driver.update_pace(replace(observation, time=17), 0.2)
    assert driver.yield_to is None
    belief.station = 1040
    driver.beliefs["trailer"] = Belief(np.full(100, 0.01), 960, 32, car.lane)
    driver.update_pace(replace(observation, time=18), 0.2)
    assert driver.yield_to is None


def test_rollout_accounts_for_braking_behind_slower_traffic(
    bank: TrajectoryBank, observation: Observation
) -> None:
    car = replace(observation.ego, station=1000, speed=30)
    observation = replace(observation, ego=car)
    targets = np.array([0], dtype=np.int64)
    belief = Belief(np.zeros(100), 1030, 10, float(bank.offsets[0, 0]))
    belief.probabilities[0] = 1
    driver = DiscreteDriver(bank, Options(), seed=7)
    driver.beliefs["other"] = belief
    constrained, _ = driver.forecast(observation, targets, 60)
    driver.options = Options(traffic_rollout=False)
    free, _ = driver.forecast(observation, targets, 60)
    assert free[0, -1] - constrained[0, -1] > 10
    assert np.all(np.diff(constrained[0]) > 0)


@pytest.mark.parametrize("lost_observation", [False, True])
def test_speed_caps_preserve_corner_targets_and_boost_only_for_a_challenger(
    bank: TrajectoryBank, observation: Observation, lost_observation: bool
) -> None:
    driver = DiscreteDriver(bank, Options(normal_speed_kmh=280, boost_speed_kmh=310), seed=7)
    line, straight_sample = np.unravel_index(np.argmax(bank.speeds), bank.speeds.shape)
    driver.source = int(line)
    driver.target = driver.source
    spacing = bank.policy.lap_length / bank.speeds.shape[1]
    straight = int(straight_sample) * spacing
    corner_sample = int(np.argmin(bank.speeds[driver.source]))
    corner = corner_sample * spacing
    assert driver.sample(straight)[2] * 3.6 == pytest.approx(280)
    corner_speed = driver.sample(corner)[2]
    assert corner_speed == pytest.approx(bank.speeds[driver.source, corner_sample])
    observation = replace(observation, time=10, ego=replace(observation.ego, station=1000, speed=60))
    driver.beliefs["other"] = Belief(np.full(100, 0.01), 960, 60, 0)
    driver.update_speed_cap(observation, 0.2)
    assert driver.boost_to is None
    driver.beliefs["other"].station = 1040
    for _ in range(5):
        driver.update_speed_cap(observation, 0.2)
    assert driver.boost_to == "other"
    assert driver.sample(straight)[2] * 3.6 == pytest.approx(310)
    assert driver.sample(corner)[2] == pytest.approx(corner_speed)
    assert driver.pace == 1
    if lost_observation:
        driver.beliefs["other"].age = 2
        driver.update_speed_cap(replace(observation, time=11), 0.2)
        assert driver.boost_to == "other"
        observation = replace(observation, time=23)
    else:
        driver.beliefs["other"].station = 987
    driver.update_speed_cap(observation, 0.2)
    assert driver.boost_to is None
    assert driver.speed_cap * 3.6 == pytest.approx(310 - 0.4 * 3.6)


def test_speed_cap_validation_and_equal_cap_control(bank: TrajectoryBank, observation: Observation) -> None:
    with pytest.raises(ValidationError, match="Boost speed"):
        Options(normal_speed_kmh=310, boost_speed_kmh=280)
    driver = DiscreteDriver(bank, Options(normal_speed_kmh=280, boost_speed_kmh=280), seed=7)
    driver.beliefs["other"] = Belief(np.full(100, 0.01), observation.ego.station + 40, 30, 0)
    driver.update_speed_cap(observation, 0.2)
    assert driver.boost_to is None
    assert driver.speed_cap * 3.6 == pytest.approx(280)


def test_saved_line_retains_qualifying_pace_in_discrete_driver(tmp_path: Path) -> None:
    run(RunOptions(racers=1, fixed=True, output=tmp_path))
    result = RaceResult.model_validate_json((tmp_path / "results.json").read_text())
    assert result.racers[0].finished
    assert all(lap.valid for lap in result.racers[0].laps)
    assert len(result.racers[0].laps) == 3
    assert all(lap.seconds < 82 for lap in result.racers[0].laps[1:])


def test_tracking_recovery_preserves_clean_pace_and_limits_excess_deviation(
    bank: TrajectoryBank, observation: Observation
) -> None:
    driver = DiscreteDriver(bank, Options(), seed=7)
    station = 1000.0
    x, y = driver.path(station)
    car = replace(observation.ego, station=station, x=x, y=y, speed=80)
    assert driver.following_speed(replace(observation, ego=car)) == 200
    sample = int(station / car.lap_length * len(driver.reference_errors))
    displaced = replace(car, x=x + float(driver.reference_errors[sample]) + 1)
    assert driver.following_speed(replace(observation, ego=displaced)) < car.speed


def test_fast_race_finishes_valid_laps_without_contact(tmp_path: Path) -> None:
    summary = run(RunOptions(racers=2, start_line=0, seconds=300, output=tmp_path))
    assert summary["finished"] == 2
    assert summary["all_laps_valid"] is True
    assert summary["yield_events"] == 0
    assert summary["overlap_episodes"] == 0
    assert summary["failures"] == {}
    result = RaceResult.model_validate_json((tmp_path / "results.json").read_text())
    assert all(lap.seconds < 83 for racer in result.racers for lap in racer.laps[1:])


def test_collision_risk_distinguishes_shared_and_clear_corridors() -> None:
    longitudinal = np.zeros((1, 3))
    times = np.array([[1.0, 2.0, 3.0]])
    shared = collision_risk(longitudinal, np.zeros((8, 1, 3)), times, 0.1, 0)
    clear = collision_risk(longitudinal, np.full((8, 1, 3), 3.0), times, 0.1, 0)
    assert np.all(shared == 1)
    assert np.all(clear == 0)


def test_opponent_forecasts_start_at_observed_lateral_position(bank: TrajectoryBank) -> None:
    driver = DiscreteDriver(bank, Options(), seed=7)
    belief = Belief(np.full(100, 0.01), 1000, 80, 2.5)
    predicted = driver.opponent_lanes(belief, np.array([1000.0]), 0)
    assert np.allclose(predicted, belief.lane)


def test_nominal_racing_line_motion_does_not_become_lane_change_velocity(
    bank: TrajectoryBank, observation: Observation
) -> None:
    driver = DiscreteDriver(bank, Options(), seed=7)
    driver.last_update = 1
    probabilities = np.zeros(100)
    probabilities[0] = 1
    station = 1000.0
    initial_lane = float(lookup(bank.offsets, np.array([0]), np.array([station]), bank.policy.lap_length)[0])
    belief = Belief(probabilities, station, 40, initial_lane)
    name = observation.opponents[0].name
    driver.beliefs[name] = belief
    station += 8
    lane = float(lookup(bank.offsets, np.array([0]), np.array([station]), bank.policy.lap_length)[0])
    car = replace(observation.ego, station=station, x=0, y=0)
    opponent = replace(observation.opponents[0], state=replace(car, lane=lane, speed=40))
    driver.update_beliefs(replace(observation, ego=car, opponents=(opponent,), time=1.2))
    assert belief.lateral_speed == pytest.approx(0, abs=1e-10)


def test_terminal_traffic_penalty_values_available_passing_corridor(bank: TrajectoryBank) -> None:
    driver = DiscreteDriver(bank, Options(normal_speed_kmh=320, boost_speed_kmh=352), seed=7)
    probabilities = np.zeros(100)
    probabilities[0] = 1
    stations = np.array([1000.0, 1000.0])
    lanes = lookup(bank.offsets, np.array([0, 0]), stations, bank.policy.lap_length)
    leader_lane = float(lookup(bank.offsets, np.array([0]), np.array([1050.0]), bank.policy.lap_length)[0])
    driver.beliefs["leader"] = Belief(probabilities, 1050, 80, leader_lane)
    lanes[1] += 4
    penalty = driver.terminal_traffic_penalty(stations, lanes, np.full(2, 95.0), 0)
    assert penalty[0] > 0
    assert penalty[1] == 0
    driver.options = Options(normal_speed_kmh=320, boost_speed_kmh=320)
    assert np.all(driver.terminal_traffic_penalty(stations, lanes, np.full(2, 95.0), 0) == 0)


@pytest.mark.parametrize("leader_speed", [0.0, 30.0, 80.0])
@pytest.mark.parametrize("gap", [12.0, 40.0, 80.0])
def test_boost_following_limit_reserves_reaction_and_stopping_distance(
    bank: TrajectoryBank, leader_speed: float, gap: float
) -> None:
    driver = DiscreteDriver(bank, Options(normal_speed_kmh=320, boost_speed_kmh=352), seed=7)
    probabilities = np.zeros(100)
    probabilities[0] = 1
    leader_lane = float(
        lookup(bank.offsets, np.array([0]), np.array([1000 + gap]), bank.policy.lap_length)[0]
    )
    ego_lane = float(lookup(bank.offsets, np.array([0]), np.array([1000.0]), bank.policy.lap_length)[0])
    belief = Belief(probabilities, 1000 + gap, leader_speed, leader_lane)
    driver.beliefs["leader"] = belief
    driver.boost_to = "leader"
    allowed = float(driver.traffic_speed(np.array([1000.0]), np.array([ego_lane]), np.array([90.0]))[0])

    def stopping_distance(speed: float) -> float:
        samples = np.linspace(0, speed, 4097)
        ratio = np.clip(
            samples * 17 / driver.tuning["maxForwardSpeed"] / driver.tuning["brakeFullEffectSpeed"], 0, 1
        )
        fade = ratio**2 * (3 - 2 * ratio)
        scale = (
            driver.tuning["brakeLowSpeedScale"]
            + (1 - driver.tuning["brakeLowSpeedScale"]) * fade ** driver.tuning["brakeSpeedCurveExponent"]
        )
        return float(np.trapezoid(samples / (driver.braking * scale), samples))

    clearance = gap - 5.2 - 2 * np.sqrt(belief.variance)
    assert stopping_distance(allowed) + allowed * 0.05 <= stopping_distance(leader_speed) + clearance + 0.01


def test_drs_race_completes_a_clean_pass(tmp_path: Path) -> None:
    summary = run(RunOptions(normal_speed_kmh=320, boost_speed_kmh=352, boost_distance=160, output=tmp_path))
    assert summary["finished"] == 2
    assert summary["all_stints_valid"] is True
    passes = summary["clean_passes"]
    assert isinstance(passes, int)
    assert passes >= 1
    assert summary["overlap_episodes"] == 0
    assert summary["failures"] == {}
