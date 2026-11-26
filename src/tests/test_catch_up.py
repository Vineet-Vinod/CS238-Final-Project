from racing.algorithms.catch_up import CatchUpDriver, race_config
from racing.algorithms.hill_climb import FollowingDriver
from racing.helpers.environment import RaceEnvironment


def test_catch_up_driver_closes_gap_without_overtaking() -> None:
    config = race_config()
    with RaceEnvironment(config) as environment:
        leader, follower = environment.racers
        assert isinstance(leader.driver, FollowingDriver)
        assert isinstance(follower.driver, CatchUpDriver)
        lap_length = leader.state.lap_length
        initial_gap = (leader.state.station - follower.state.station + lap_length / 2) % lap_length - lap_length / 2

        gap_after_warmup = None
        gap_when_leader_finished = None
        faster_action_seen = False
        while not environment.done:
            observation = environment.observations()[follower.name]
            if observation.ego.completed_laps >= 1:
                regular_action = leader.driver.act(observation)
                catch_up_action = follower.driver.act(observation)
                faster_action_seen |= (
                    catch_up_action.throttle > regular_action.throttle
                    or catch_up_action.brake < regular_action.brake
                )

            environment.step()
            gap = initial_gap + leader.distance - follower.distance
            if not leader.finished:
                assert gap > 0
            elif gap_when_leader_finished is None:
                gap_when_leader_finished = gap
            if gap_after_warmup is None and len(follower.laps) >= 1:
                gap_after_warmup = gap

        result = environment.result()

    assert gap_after_warmup is not None
    assert gap_when_leader_finished is not None
    assert faster_action_seen
    assert gap_when_leader_finished < gap_after_warmup
    assert all(racer.finished and len(racer.laps) == 3 for racer in result.racers)
    assert all(lap.valid for racer in result.racers for lap in racer.laps)
    assert all(racer.contact_count == 0 for racer in result.racers)
