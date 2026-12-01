from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.experiment import RunOptions, run
from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, FloatArray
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
    assert np.all(mcts_bank.profiles[0] <= 320 / 3.6)
    assert np.all(mcts_bank.profiles[1] <= 352 / 3.6)
    assert mcts_bank.minimum_separation >= 0.30
    assert np.all(mcts_bank.validated_laps <= mcts_bank.validated_laps[0] * 1.1)
    assert np.all(mcts_bank.station_factors > 0)
    assert np.all(np.isfinite(mcts_bank.model_speeds))
    with pytest.raises(ValueError):
        mcts_bank.model_offsets[0, 0] = 0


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


def test_decisions_run_at_ten_hertz(mcts_bank: Bank, positions_observation: Observation) -> None:
    driver = MCTSDriver(
        mcts_bank, Options(iterations=4, horizon_seconds=1, budget_ms=0, synchronized=True), 7
    )
    for step in range(61):
        driver.act(replace(positions_observation, time=step / 120))
    assert driver.stats.decisions == 6
    assert driver.last_decision_time == pytest.approx(0.5)


def test_boost_actions_require_a_two_second_headway(mcts_bank: Bank) -> None:
    planner = NativePlanner(mcts_bank, Options(iterations=32, budget_ms=0, horizon_seconds=2))
    probabilities = np.zeros((1, 50))
    probabilities[0, 0] = 1
    far = scene(mcts_bank, gap=300)
    decision = planner.search(far, probabilities, seed=7)
    assert not decision.eligible
    assert np.sum(decision.legal[50:]) == 0
    assert decision.action < 50
    assert np.array_equal(
        planner.predict(far, np.zeros(2, dtype=np.int64), 50),
        planner.predict(far, np.zeros(2, dtype=np.int64), 0),
    )
    close = scene(mcts_bank, gap=100)
    decision = planner.search(close, probabilities, seed=7)
    assert decision.eligible
    assert decision.legal[50] == 1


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


@pytest.mark.parametrize(
    "parameters", [{"initial_line": 50}, {"trajectories": 51}, {"boost_speed_kmh": 300}, {"iterations": 0}]
)
def test_invalid_planner_options_are_rejected(parameters: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Options.model_validate(parameters)


def test_fixed_reference_retains_native_pace(tmp_path: Path) -> None:
    summary = run(
        RunOptions(
            cars=1,
            output=tmp_path,
            planner=Options(planning=False, normal_speed_kmh=352, boost_speed_kmh=352),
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
