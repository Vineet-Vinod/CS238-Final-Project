from racing.algorithms.overtake import OvertakingDriver, race_config
from racing.helpers.environment import RaceEnvironment


def test_overtaking_driver_passes_leader_without_contact() -> None:
    with RaceEnvironment(race_config()) as environment:
        leader, overtaker = environment.racers
        assert isinstance(overtaker.driver, OvertakingDriver)
        lap_length = leader.state.lap_length
        initial_gap = (leader.state.station - overtaker.state.station + lap_length / 2) % lap_length - lap_length / 2
        passed_while_leader_active = False

        while not environment.done:
            environment.step()
            gap = initial_gap + leader.distance - overtaker.distance
            passed_while_leader_active |= gap < 0 and not leader.finished

        result = environment.result()

    assert overtaker.driver.completed_passes >= 1
    assert passed_while_leader_active
    assert all(racer.finished and len(racer.laps) == 3 for racer in result.racers)
    assert all(lap.valid for racer in result.racers for lap in racer.laps)
    assert all(racer.contact_count == 0 for racer in result.racers)
