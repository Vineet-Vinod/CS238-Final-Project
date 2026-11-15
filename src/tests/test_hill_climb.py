from dataclasses import replace

import pytest

from racing.algorithms.hill_climb import race_config
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import RaceEnvironment
from racing.helpers.simulator import Simulator

DATA = ROOT / "Content/Data"


def test_following_driver_brakes_for_close_traffic() -> None:
    config = RaceConfig(racers=(DriverConfig(name="leader", algorithm="racing_line"),
                                DriverConfig(name="follower", algorithm="follow_line")))
    with RaceEnvironment(config) as environment:
        observations = environment.observations()
        leader = environment.racers[0].driver.act(observations["leader"])
        closing = replace(observations["follower"], ego=replace(observations["follower"].ego, speed=20))
        follower = environment.racers[1].driver.act(closing)
        assert leader.throttle > 0
        assert follower.throttle == 0
        assert follower.brake > 0


def test_python_baseline_matches_native_physics_reference() -> None:
    with Simulator(DATA) as simulator:
        text = (ROOT / "Content/Data/silverstone.ffline").read_text()
        python = simulator.evaluate(text, None)
        native = simulator.reference_evaluate(text)
        assert python.valid and native.valid
        assert python.completed_laps == 3
        assert python.pushlap_seconds == pytest.approx(native.pushlap_seconds, abs=0.01)
        # Compiler floating-point contraction changes this by sub-millisecond amounts.
        # Keep the baseline within 1 ms (well below the 1/120 s physics step).
        assert native.pushlap_seconds == pytest.approx(81.50325425197246, rel=0, abs=0.001)


def test_hill_climb_sample_runs_three_clean_laps() -> None:
    config = race_config()
    assert len(config.racers) == 3
    with RaceEnvironment(config) as environment:
        assert {type(racer.driver).__module__ for racer in environment.racers} == {
            "racing.algorithms.hill_climb"}
        while not environment.done:
            environment.step()
        result = environment.result()
    assert all(racer.finished and len(racer.laps) == 3 for racer in result.racers)
    assert all(lap.valid for racer in result.racers for lap in racer.laps)
    assert all(racer.contact_count == 0 for racer in result.racers)
