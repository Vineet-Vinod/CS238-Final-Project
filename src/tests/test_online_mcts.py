import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.belief import update_beliefs
from racing.algorithms.online_mcts.experiment import RunOptions, run, starting_grid
from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, FloatArray, OpponentBelief
from racing.algorithms.online_mcts.options import Options
from racing.algorithms.online_mcts.planner import NativePlanner
from racing.helpers.config import ROOT, DriverConfig, RaceConfig, RaceResult
from racing.helpers.environment import RaceEnvironment
from racing.helpers.racing_dataclasses import Observation


@pytest.fixture(scope="module")
def mcts_bank() -> Bank:
    return build_bank(ROOT / "Content/Data/silverstone.ffline", ROOT / "Content/Data")


@pytest.fixture(scope="module")
def positions_observation() -> Observation:
    config = RaceConfig(
        racers=(DriverConfig(name="ego", algorithm="brake"), DriverConfig(name="other", algorithm="brake"))
    )
    with RaceEnvironment(config) as environment:
        return environment.observations()["ego"]


def scene(bank: Bank, speed: float = 90, gap: float | None = None) -> FloatArray:
    result = np.zeros((1 if gap is None else 2, 11))
    station = 1473.0
    sample = int(station * bank.offsets.shape[1] / bank.policy.lap_length)
    result[0] = (station, speed, bank.model_offsets[0, sample], 0, 0, 0, 0, 0, 0, 0, 1)
    if gap is not None:
        other_station = station + gap
        other_sample = int(other_station * bank.offsets.shape[1] / bank.policy.lap_length)
        result[1] = (
            other_station,
            80,
            bank.model_offsets[0, other_sample],
            -1,
            -1,
            0,
            0,
            0,
            -1 if gap > 0 else 1,
            0,
            0,
        )
    return result


def test_fifty_geometries_have_two_speed_modes_and_native_validation(mcts_bank: Bank) -> None:
    assert mcts_bank.positions.shape == (50, 768, 2)
    assert mcts_bank.profiles.shape == (2, 50, 768)
    assert np.allclose(
        mcts_bank.profiles[0], np.maximum(0, np.minimum(mcts_bank.speeds, 320 / 3.6) - 30 / 3.6)
    )
    assert np.all(mcts_bank.profiles[1] <= 352 / 3.6)
    assert mcts_bank.minimum_separation >= 0.30
    assert np.all(mcts_bank.validated_laps <= mcts_bank.validated_laps[0] * 1.1)
    assert np.all(mcts_bank.station_factors > 0)
    assert np.all(np.isfinite(mcts_bank.model_speeds))
    with pytest.raises(ValueError):
        mcts_bank.model_offsets[0, 0] = 0


def test_normal_profiles_lose_30_kmh_everywhere_and_boost_profiles_are_unchanged(mcts_bank: Bank) -> None:
    normal = MCTSDriver(mcts_bank, Options(), 7)
    boosted = MCTSDriver(mcts_bank, Options(), 7)
    boosted.mode = 1
    boosted.speed_cap = 352 / 3.6
    for station in np.linspace(0, mcts_bank.policy.lap_length, 128, endpoint=False):
        raw = mcts_bank.sample(0, float(station))[2]
        assert normal.sample(float(station))[2] == pytest.approx(max(0, min(raw, 320 / 3.6) - 30 / 3.6))
        assert boosted.sample(float(station))[2] == pytest.approx(min(raw, 352 / 3.6))
    without_penalty = NativePlanner(mcts_bank, Options(normal_speed_penalty_kmh=0))
    with_penalty = NativePlanner(mcts_bank, Options())
    state = scene(mcts_bank, speed=80)
    intents = np.zeros(1, dtype=np.int64)
    assert (
        with_penalty.predict(state, intents, 0, steps=10)[1]
        < without_penalty.predict(state, intents, 0, steps=10)[1]
    )
    following = scene(mcts_bank, speed=80, gap=300)
    intents = np.zeros(2, dtype=np.int64)
    assert with_penalty.predict(following, intents, 50, steps=10)[1] == pytest.approx(
        without_penalty.predict(following, intents, 50, steps=10)[1]
    )


def test_policy_does_not_read_opponents_hidden_kinematics(
    mcts_bank: Bank, positions_observation: Observation
) -> None:
    options = Options(iterations=8, horizon_seconds=1, budget_ms=0, synchronized=True)
    first = MCTSDriver(mcts_bank, options, seed=7)
    second = MCTSDriver(mcts_bank, options, seed=7)
    opponent = positions_observation.opponents[0]
    altered = replace(
        opponent,
        state=replace(
            opponent.state, station=3000, lane=-100, speed=110, vx=-500, vy=800, heading=2, completed_laps=42
        ),
    )
    action = first.act(positions_observation)
    other_action = second.act(replace(positions_observation, opponents=(altered,)))
    assert action == other_action
    assert first.target == second.target and first.mode == second.mode
    belief = first.beliefs[opponent.name]
    other_belief = second.beliefs[opponent.name]
    assert np.array_equal(belief.probabilities, other_belief.probabilities)
    assert belief.station == other_belief.station and belief.speed == other_belief.speed


def test_opponent_speed_uses_physical_displacement_at_a_corner(
    mcts_bank: Bank, positions_observation: Observation
) -> None:
    beliefs: dict[str, OpponentBelief] = {}
    opponent = positions_observation.opponents[0]
    points = [(-72.78713091681985, -275.51525160845586), (-71.48793658088235, -278.58967141544116)]
    dt = 2 / 15
    for index, (x, y) in enumerate(points):
        observation = replace(
            positions_observation,
            time=index * dt,
            opponents=(replace(opponent, state=replace(opponent.state, x=x, y=y)),),
        )
        update_beliefs(mcts_bank, beliefs, observation)
    physical_speed = math.dist(points[0], points[1]) / dt
    assert 0 < beliefs[opponent.name].speed <= physical_speed


def test_decisions_run_at_ten_hertz(mcts_bank: Bank, positions_observation: Observation) -> None:
    driver = MCTSDriver(
        mcts_bank, Options(iterations=4, horizon_seconds=1, budget_ms=0, synchronized=True), 7
    )
    for step in range(61):
        driver.act(replace(positions_observation, time=step / 120))
    assert driver.stats.decisions == 6
    assert driver.last_decision_time == pytest.approx(0.5)


@pytest.mark.parametrize("speed", [20, 90])
def test_boost_actions_require_a_car_ahead_within_500_metres(mcts_bank: Bank, speed: int) -> None:
    planner = NativePlanner(mcts_bank, Options(iterations=32, budget_ms=0, horizon_seconds=2))
    probabilities = np.zeros((1, 50))
    probabilities[0, 0] = 1
    far = scene(mcts_bank, speed=speed, gap=501)
    decision = planner.search(far, probabilities, seed=7)
    assert not decision.eligible
    assert np.sum(decision.legal[50:]) == 0
    assert decision.action < 50
    assert np.array_equal(
        planner.predict(far, np.zeros(2, dtype=np.int64), 50),
        planner.predict(far, np.zeros(2, dtype=np.int64), 0),
    )
    close = scene(mcts_bank, speed=speed, gap=500)
    decision = planner.search(close, probabilities, seed=7)
    assert decision.eligible
    assert decision.legal[50] == 1
    assert np.sum(decision.legal[:50]) == 0


@pytest.mark.parametrize("gap, expected", [(499, True), (500, True), (501, False), (-10, False)])
def test_executor_boost_eligibility_depends_only_on_distance(
    mcts_bank: Bank, positions_observation: Observation, gap: int, expected: bool
) -> None:
    driver = MCTSDriver(mcts_bank, Options(), 7)
    opponent = positions_observation.opponents[0]
    station, _ = mcts_bank.project(opponent.state.x, opponent.state.y)
    for speed in (20, 90):
        observation = replace(
            positions_observation,
            ego=replace(positions_observation.ego, station=station - gap, speed=speed),
        )
        assert driver.eligible(observation) is expected


def test_profile_switches_with_eligibility_between_planning_decisions(
    mcts_bank: Bank, positions_observation: Observation
) -> None:
    driver = MCTSDriver(mcts_bank, Options(), 7)
    driver.next_decision = 10
    opponent = positions_observation.opponents[0]
    station, _ = mcts_bank.project(opponent.state.x, opponent.state.y)
    observation = replace(
        positions_observation, ego=replace(positions_observation.ego, station=station - 500)
    )
    driver.act(observation)
    assert driver.mode == 1
    assert driver.speed_cap == 352 / 3.6
    driver.act(replace(observation, opponents=()))
    assert driver.mode == 0
    assert driver.speed_cap == 320 / 3.6


def test_recovery_does_not_ratchet_speed_down_below_the_line_target(
    mcts_bank: Bank, positions_observation: Observation
) -> None:
    driver = MCTSDriver(mcts_bank, Options(normal_speed_kmh=352), 7)
    station = 1473.0
    x, y, profile = mcts_bank.sample(0, station)
    limits = []
    for speed in (20, 40):
        observation = replace(
            positions_observation,
            opponents=(),
            ego=replace(positions_observation.ego, station=station, x=x + 5, y=y, speed=speed),
        )
        limit = driver.following_speed(observation)
        assert driver.tracking_excess > 0
        assert speed < limit < profile
        limits.append(limit)
    assert limits[0] == limits[1]
    planner = NativePlanner(mcts_bank, Options())
    state = scene(mcts_bank, speed=20)
    state[0, 2] += 5
    prediction = planner.predict(state, np.zeros(1, dtype=np.int64), 0)
    assert prediction[1] > state[0, 1]


def test_collision_shield_uses_geometry_and_observed_lateral_convergence(
    mcts_bank: Bank, positions_observation: Observation
) -> None:
    driver = MCTSDriver(mcts_bank, Options(), 7)
    station = 1473.0
    x, y, _ = mcts_bank.sample(0, station)
    before, after = mcts_bank.sample(0, station - 4), mcts_bank.sample(0, station + 4)
    heading = math.atan2(after[1] - before[1], after[0] - before[0])
    fx, fy = math.cos(heading), math.sin(heading)
    nx, ny = -fy, fx
    ego = replace(
        positions_observation.ego,
        station=station,
        x=x,
        y=y,
        heading=heading,
        speed=80,
        vx=80 * fx,
        vy=80 * fy,
        lane=0,
    )
    opponent = positions_observation.opponents[0]
    state = replace(opponent.state, x=x + 15 * fx + 4.5 * nx, y=y + 15 * fy + 4.5 * ny)
    observation = replace(positions_observation, ego=ego, opponents=(replace(opponent, state=state),))
    other_station, lane = mcts_bank.project(state.x, state.y)
    belief = OpponentBelief(
        np.full(50, 1 / 50),
        other_station,
        60,
        lane,
        0,
        0,
        state.x,
        state.y,
        vx=60 * fx - 3 * nx,
        vy=60 * fy - 3 * ny,
    )
    driver.beliefs[opponent.name] = belief
    driver.following_speed(observation)
    assert driver.collision_limit < ego.speed
    physical_limit = driver.collision_limit
    driver.following_speed(replace(observation, ego=replace(ego, station=station + 40)))
    assert driver.collision_limit == physical_limit


def test_mcts_keeps_the_fast_baseline_and_builds_observation_children(mcts_bank: Bank) -> None:
    planner = NativePlanner(mcts_bank, Options(iterations=128, budget_ms=0, horizon_seconds=3))
    state = scene(mcts_bank, speed=20)
    state[0, 3:5] = 6
    decision = planner.search(state, np.zeros((1, 50)), seed=7)
    assert decision.legal[0] == 1
    assert decision.visits[0] > 0
    assert np.sum(decision.visits) == 128
    assert 1 < decision.nodes <= 129
    assert decision.depth > 0


def test_blend_cannot_teleport_to_another_geometry(mcts_bank: Bank) -> None:
    planner = NativePlanner(mcts_bank, Options(iterations=16, budget_ms=0, horizon_seconds=1))
    state = scene(mcts_bank)
    state[0, 4] = 6
    state[0, 5] = state[0, 0] - 50
    state[0, 6] = 200
    decision = planner.search(state, np.zeros((1, 50)), seed=7)
    assert decision.action == 6
    assert decision.legal[0] == 0
    intents = np.zeros(1, dtype=np.int64)
    assert np.array_equal(planner.predict(state, intents, 2), planner.predict(state, intents, 6))


def test_pass_reward_is_paid_once_for_a_completed_order_reversal(mcts_bank: Bank) -> None:
    state = scene(mcts_bank, gap=5.2)
    state[1, 1] = 0
    state[1, 2] += 8
    intents = np.zeros(2, dtype=np.int64)
    rewarded = NativePlanner(mcts_bank, Options(pass_reward=8))
    progress_only = NativePlanner(mcts_bank, Options(pass_reward=0))
    first = rewarded.predict(state, intents, 50, steps=10)
    second = progress_only.predict(state, intents, 50, steps=10)
    assert first[-1] == 0
    assert first[-2] - second[-2] == pytest.approx(8)


def test_rollout_completes_a_pass_before_returning_to_the_reference(mcts_bank: Bank) -> None:
    planner = NativePlanner(mcts_bank, Options())
    intents = np.zeros(2, dtype=np.int64)
    probabilities = np.zeros((1, 50))
    probabilities[0, 0] = 1
    sample = int(1473 * mcts_bank.offsets.shape[1] / mcts_bank.policy.lap_length)
    for gap, expected in [(40, 6), (-30, 0)]:
        state = scene(mcts_bank, speed=20, gap=gap)
        state[0, 3:5] = 6
        state[0, 2] = mcts_bank.model_offsets[6, sample]
        state[1, 1] = 10
        decision = planner.search(state, probabilities, 7)
        mode = 50 if gap > 0 else 0
        assert decision.legal[mode] == 1
        comparison = planner.compare(state, intents, expected + mode)
        assert comparison.incumbent_action % 50 == expected


@pytest.mark.parametrize("seed", [7, 19, 41])
@pytest.mark.parametrize("planning_step", [0.1, 0.5])
def test_equivalent_policies_share_the_same_future_randomness(
    mcts_bank: Bank, seed: int, planning_step: float
) -> None:
    planner = NativePlanner(mcts_bank, Options(opponent_switch_rate=2, planning_step_seconds=planning_step))
    state = scene(mcts_bank, speed=70, gap=12)
    state[1, 1] = 70
    comparison = planner.compare(state, np.zeros(2, dtype=np.int64), 0, seed)
    assert comparison.incumbent_action == 50
    assert comparison.candidate_value == comparison.baseline_value


def test_action_selection_compares_complete_policies(mcts_bank: Bank) -> None:
    planner = NativePlanner(mcts_bank, Options())
    state = scene(mcts_bank, speed=20, gap=40)
    state[0, 3:5] = 6
    state[1, 1] = 10
    probabilities = np.zeros((1, 50))
    probabilities[0, 0] = 1
    decision = planner.search(state, probabilities, 7)
    assert decision.comparison_samples == 3
    assert 2 <= np.sum(np.isfinite(decision.policy_values)) <= 4
    assert decision.policy_values[decision.action] >= decision.baseline_value
    assert decision.nodes <= decision.iterations + 1


@pytest.mark.parametrize(
    "parameters",
    [
        {"initial_line": 50},
        {"trajectories": 51},
        {"boost_speed_kmh": 300},
        {"iterations": 0},
        {"normal_speed_penalty_kmh": -1},
    ],
)
def test_invalid_planner_options_are_rejected(parameters: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Options.model_validate(parameters)


@pytest.mark.parametrize("planning", [False, True])
def test_reference_retains_native_pace(tmp_path: Path, planning: bool) -> None:
    summary = run(
        RunOptions(
            cars=1,
            output=tmp_path,
            planner=Options(
                planning=planning, normal_speed_kmh=352, boost_speed_kmh=352, normal_speed_penalty_kmh=0
            ),
        )
    )
    assert summary["all_stints_valid"] is True
    result = RaceResult.model_validate_json((tmp_path / "results.json").read_text())
    assert all(lap.seconds < 82 for lap in result.racers[0].laps[1:])


@pytest.mark.parametrize("shape", [(1, 10), (0, 11), (17, 11)])
def test_native_boundary_rejects_invalid_state_shapes(mcts_bank: Bank, shape: tuple[int, int]) -> None:
    planner = NativePlanner(mcts_bank, Options())
    with pytest.raises(ValueError):
        planner.search(np.zeros(shape), np.zeros((1, 50)), 7)


def test_mcts_completes_a_native_two_car_stint(tmp_path: Path) -> None:
    summary = run(RunOptions(output=tmp_path))
    assert summary["all_stints_valid"] is True
    assert summary["contacts"] == 0
    assert summary["finished"] == 2
    decisions = summary["decisions"]
    assert isinstance(decisions, int)
    assert decisions > 5000


@pytest.mark.parametrize("horizon", [6.0, 12.3, 18.0])
def test_coarse_choices_preserve_fine_physics_and_discounted_value(mcts_bank: Bank, horizon: float) -> None:
    state = scene(mcts_bank, speed=70)
    intents = np.zeros(1, dtype=np.int64)
    fine = NativePlanner(mcts_bank, Options(horizon_seconds=horizon))
    coarse = NativePlanner(mcts_bank, Options(horizon_seconds=horizon, planning_step_seconds=0.5))
    assert coarse.compare(state, intents, 0).baseline_value == pytest.approx(
        fine.compare(state, intents, 0).baseline_value, abs=1e-10
    )
    assert np.array_equal(
        coarse.predict(state, intents, 0, steps=40), fine.predict(state, intents, 0, steps=40)
    )


@pytest.mark.parametrize("step", [0.05, 0.15, 0.25])
def test_coarse_choices_require_whole_fine_steps(step: float) -> None:
    with pytest.raises(ValidationError, match="whole multiple"):
        Options(planning_step_seconds=step)


@pytest.mark.parametrize("penalty", [0.75, 1.0])
def test_position_loss_can_cost_less_than_a_pass(mcts_bank: Bank, penalty: float) -> None:
    state = scene(mcts_bank, speed=0, gap=-5.2)
    state[1, 1] = 90
    state[1, 2] += 8
    intents = np.zeros(2, dtype=np.int64)
    rewarded = NativePlanner(mcts_bank, Options(pass_reward=2, loss_penalty=penalty))
    progress_only = NativePlanner(mcts_bank, Options(pass_reward=0))
    first = rewarded.predict(state, intents, 0, steps=3)
    second = progress_only.predict(state, intents, 0, steps=3)
    assert first[-1] == 0
    assert first[-2] - second[-2] == pytest.approx(-2 * penalty)


def test_passing_corridor_must_stay_on_one_side(mcts_bank: Bank) -> None:
    from racing.algorithms.online_mcts.study import corridors

    offsets = np.zeros_like(mcts_bank.model_offsets)
    speeds = np.repeat(mcts_bank.speeds[:1], 50, axis=0)
    offsets[1] = 3
    bank = replace(mcts_bank, model_offsets=offsets, speeds=speeds)
    count, penalty = corridors(bank, leader=0, sample=0)
    assert count == 1
    assert penalty == pytest.approx(0)
    offsets[1, 1::2] = -3
    count, penalty = corridors(bank, leader=0, sample=0)
    assert count == 0
    assert math.isnan(penalty)


@pytest.mark.parametrize("speed", [20, 70, 90])
def test_passing_candidates_get_search_and_comparison_slots(mcts_bank: Bank, speed: int) -> None:
    state = scene(mcts_bank, speed=speed, gap=40)
    probabilities = np.zeros((1, 50))
    probabilities[0, 0] = 1
    baseline = NativePlanner(mcts_bank, Options()).search(state, probabilities, 7)
    decision = NativePlanner(mcts_bank, Options(passing_prior=True)).search(state, probabilities, 7)
    passing = decision.passing_actions[decision.passing_actions >= 0]
    assert 1 <= len(passing) <= 2
    assert np.array_equal(decision.legal, baseline.legal)
    assert np.all(decision.legal[passing] == 1)
    assert np.all(decision.visits[passing] > 0)
    assert np.all(np.isfinite(decision.policy_values[passing]))
    assert np.sum(np.isfinite(decision.policy_values)) <= 4
    assert decision.nodes <= 17
    assert decision.iterations == baseline.iterations == 16


def test_passing_prior_does_not_change_the_leaders_search(mcts_bank: Bank) -> None:
    state = scene(mcts_bank, speed=70, gap=-40)
    probabilities = np.zeros((1, 50))
    probabilities[0, 0] = 1
    baseline = NativePlanner(mcts_bank, Options()).search(state, probabilities, 7)
    decision = NativePlanner(mcts_bank, Options(passing_prior=True)).search(state, probabilities, 7)
    assert np.all(decision.passing_actions == -1)
    assert decision.action == baseline.action
    assert np.array_equal(decision.visits, baseline.visits)
    assert np.array_equal(decision.policy_values, baseline.policy_values, equal_nan=True)


def test_ten_car_staggered_grid_is_stationary_on_track_and_clear(tmp_path: Path, mcts_bank: Bank) -> None:
    from racing.helpers.environment import car_contact
    from racing.helpers.simulator import Simulator

    options = RunOptions(cars=10, laps=10, seconds=1500, grid="staggered", output=tmp_path)
    slots = starting_grid(options, mcts_bank)
    assert [slot.station for slot in slots] == pytest.approx([0.01 - 8 * i for i in range(10)])
    assert [slot.lane for slot in slots] == [3, -3] * 5
    with Simulator(ROOT / "Content/Data") as simulator:
        states = [simulator.reset(slot.station, slot.lane) for slot in slots]
    assert all(state.on_track and state.speed == 0 for state in states)
    assert not any(car_contact(a, b) for i, a in enumerate(states) for b in states[i + 1 :])


def test_projection_cache_is_bounded_and_replaced_geometry_has_a_fresh_cache(mcts_bank: Bank) -> None:
    bank = replace(mcts_bank)
    x, y = (float(value) for value in bank.centre[0])
    expected = bank.project(x, y)
    assert bank.project(x, y) == expected
    translated = replace(bank, centre=bank.centre + np.array([100.0, 0.0]))
    assert translated.project(x, y) != expected
    assert translated.project(x + 100, y) == expected
    for offset in range(600):
        bank.project(x + offset, y)
    assert len(bank._projections) <= 512
    assert bank.project(x, y) == expected


@pytest.mark.parametrize("synchronized", [False, True])
def test_parallel_controls_preserve_native_states_beliefs_and_decisions(synchronized: bool) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from racing.algorithms.online_mcts.parallel import parallel_controls

    options = Options(iterations=4, horizon_seconds=1, synchronized=synchronized)
    config = RaceConfig(
        racers=tuple(
            DriverConfig(
                name=f"car-{index}",
                algorithm="racing.algorithms.online_mcts:make_driver",
                parameters=options.model_dump(mode="json"),
            )
            for index in range(3)
        ),
        seed=7,
    )
    with (
        RaceEnvironment(config) as serial,
        RaceEnvironment(config) as parallel,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        for step in range(240):
            if step == 120:
                serial.racers[0].finished = True
                parallel.racers[0].finished = True
            serial.step()
            parallel.step(parallel_controls(parallel, pool))
            for first, second in zip(serial.racers, parallel.racers, strict=True):
                assert first.state == second.state
                assert isinstance(first.driver, MCTSDriver) and isinstance(second.driver, MCTSDriver)
                a, b = first.driver, second.driver
                assert a.last_action == b.last_action
                assert (a.source, a.target, a.mode, a.stats.decisions) == (
                    b.source,
                    b.target,
                    b.mode,
                    b.stats.decisions,
                )
                assert a.beliefs.keys() == b.beliefs.keys()
                for name in a.beliefs:
                    assert np.array_equal(a.beliefs[name].probabilities, b.beliefs[name].probabilities)
                if a.decision is not None and b.decision is not None:
                    assert np.array_equal(a.decision.visits, b.decision.visits)
                    assert np.array_equal(a.decision.policy_values, b.decision.policy_values, equal_nan=True)
        driver = parallel.racers[1].driver
        assert isinstance(driver, MCTSDriver)
        assert driver.stats.decisions == 20


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("gap", [-5, 0, 5])
def test_side_clearance_reserves_room_ahead_and_behind(
    mcts_bank: Bank, positions_observation: Observation, side: int, gap: int
) -> None:
    car = positions_observation.ego
    forward = math.cos(car.heading), math.sin(car.heading)
    normal = -forward[1], forward[0]
    other = positions_observation.opponents[0]
    other = replace(
        other,
        state=replace(
            other.state,
            x=car.x + gap * forward[0] + side * 4 * normal[0],
            y=car.y + gap * forward[1] + side * 4 * normal[1],
        ),
    )
    observation = replace(positions_observation, opponents=(other,))
    driver = MCTSDriver(mcts_bank, Options(), 7)
    driver.update_progress(observation)
    assert driver.clearance.spaces[other.name].side == side
    x, y = driver.clearance.point(car.station, car.x + side * 6 * normal[0], car.y + side * 6 * normal[1])
    _, own_lane = mcts_bank.project(x, y)
    _, other_lane = mcts_bank.project(other.state.x, other.state.y)
    assert side * (other_lane - own_lane) >= 2.95
    assert driver.state(observation)[0][0, 10] == 0
    distant = replace(other, state=replace(other.state, x=car.x + 80 * forward[0], y=car.y + 80 * forward[1]))
    driver.update_progress(replace(observation, time=0.5, opponents=(distant,)))
    assert driver.clearance.spaces
    driver.update_progress(replace(observation, time=1.01, opponents=(distant,)))
    assert not driver.clearance.spaces
    assert driver.clearance.point(car.station, car.x, car.y) == (car.x, car.y)


@pytest.mark.parametrize("closing, expected", [(20, True), (-20, False)])
def test_side_clearance_anticipates_an_approaching_car(
    mcts_bank: Bank, positions_observation: Observation, closing: int, expected: bool
) -> None:
    car = positions_observation.ego
    fx, fy = math.cos(car.heading), math.sin(car.heading)
    car = replace(car, vx=60 * fx, vy=60 * fy, speed=60)
    other = positions_observation.opponents[0]
    other = replace(other, state=replace(other.state, x=car.x - 20 * fx - 4 * fy, y=car.y - 20 * fy + 4 * fx))
    station, lane = mcts_bank.project(other.state.x, other.state.y)
    belief = OpponentBelief(
        np.full(50, 1 / 50),
        station,
        60 + closing,
        lane,
        0,
        0,
        other.state.x,
        other.state.y,
        vx=(60 + closing) * fx,
        vy=(60 + closing) * fy,
    )
    driver = MCTSDriver(mcts_bank, Options(), 7)
    driver.beliefs[other.name] = belief
    driver.update_progress(replace(positions_observation, ego=car, opponents=(other,)))
    assert bool(driver.clearance.spaces) is expected


def test_recorded_corner_squeeze_is_avoided_with_side_clearance() -> None:
    from racing.algorithms.online_mcts.replay_clearance import replay

    before = replay(False)
    after = replay(True)
    assert before.contact_time is not None and 164.2 < before.contact_time < 164.5
    assert before.reference_pose_error_m < 0.25
    assert after.contact_time is None
    assert after.on_track
    assert after.maximum_correction > 1


def test_side_clearance_leaves_free_air_controls_unchanged() -> None:
    from racing.helpers.simulator import Simulator

    options = Options(planning=False, normal_speed_penalty_kmh=0)
    bank = build_bank(ROOT / "Content/Data/silverstone.ffline", ROOT / "Content/Data")
    before = MCTSDriver(bank, options.model_copy(update={"side_clearance": False}), 7)
    after = MCTSDriver(bank, options, 7)
    with Simulator(ROOT / "Content/Data") as first, Simulator(ROOT / "Content/Data") as second:
        a, b = first.reset(0.01), second.reset(0.01)
        for step in range(2400):
            left = before.act(Observation(step / 120, 1 / 120, a, (), ()))
            right = after.act(Observation(step / 120, 1 / 120, b, (), ()))
            assert left == right
            a, b = first.step(left), second.step(right)
            assert a == b


def test_side_clearance_yields_when_no_lateral_corridor_fits(
    mcts_bank: Bank, positions_observation: Observation
) -> None:
    car = positions_observation.ego
    nx, ny = -math.sin(car.heading), math.cos(car.heading)
    template = positions_observation.opponents[0]
    opponents = tuple(
        replace(
            template, name=name, state=replace(template.state, x=car.x + offset * nx, y=car.y + offset * ny)
        )
        for name, offset in (("left", 2.1), ("right", -2.1))
    )
    driver = MCTSDriver(mcts_bank, Options(), 7)
    driver.update_progress(replace(positions_observation, opponents=opponents))
    x, y = driver.clearance.point(car.station, car.x, car.y)
    assert math.hypot(x - car.x, y - car.y) < 0.05
    assert driver.clearance.speed_limit == 0


def test_human_recording_keeps_the_final_native_pose(tmp_path: Path) -> None:
    import csv
    import gzip

    from racing.algorithms.online_mcts.human import run_recorded
    from racing.helpers.live import HEADER, NAME_BYTES
    from racing.helpers.simulator import STATE_FIELDS

    config = RaceConfig(
        racers=(
            DriverConfig(
                name="AI",
                algorithm="racing.algorithms.online_mcts:make_driver",
                parameters=Options(iterations=4, horizon_seconds=1).model_dump(mode="json"),
            ),
        ),
        seconds=0.05,
        output=tmp_path / "recording",
    )
    result = run_recorded(config)
    data = gzip.decompress((config.output / "states.bin.gz").read_bytes())
    frame_size = HEADER.size + NAME_BYTES + STATE_FIELDS * 8
    assert len(data) == 3 * frame_size
    headers = [HEADER.unpack_from(data, offset) for offset in range(0, len(data), frame_size)]
    assert [header[6] for header in headers] == [1, 4, result.steps]
    assert headers[-1][5] == 1
    decisions = list(csv.DictReader((config.output / "AI-decisions.csv").open()))
    assert len(decisions) == 3
    assert float(decisions[-1]["time_s"]) == pytest.approx(result.simulated_seconds)
    assert decisions[-1]["failure"] == "timeout"


def test_side_clearance_does_not_mistake_a_diagonal_single_file_for_overlap(
    mcts_bank: Bank, positions_observation: Observation
) -> None:
    car = replace(positions_observation.ego, heading=positions_observation.ego.heading + 0.4)
    other = positions_observation.opponents[0]
    other = replace(
        other,
        state=replace(
            other.state,
            x=car.x + 7 * math.cos(car.heading),
            y=car.y + 7 * math.sin(car.heading),
        ),
    )
    _, own_lane = mcts_bank.project(car.x, car.y)
    _, other_lane = mcts_bank.project(other.state.x, other.state.y)
    assert abs(other_lane - own_lane) > 2
    driver = MCTSDriver(mcts_bank, Options(), 7)
    driver.update_progress(replace(positions_observation, ego=car, opponents=(other,)))
    assert not driver.clearance.spaces
