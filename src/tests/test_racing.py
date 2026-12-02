import json
import math
import socket
import struct
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

import racing.helpers.session
from racing.helpers.config import ROOT, DriverConfig, RaceConfig, RaceResult
from racing.helpers.environment import DT, RaceEnvironment, car_contact
from racing.helpers.live import (
    HEADER,
    INPUT,
    MAGIC,
    NAME_BYTES,
    VERSION,
    decode_input,
    encode_frame,
    receive_exact,
)
from racing.helpers.racing_dataclasses import Action, CarState, Observation
from racing.helpers.session import run_session
from racing.helpers.simulator import STATE_FIELDS, Simulator

DATA = ROOT / "Content/Data"


def test_reject_inconsistent_config() -> None:
    with pytest.raises(ValidationError):
        RaceConfig(racers=(DriverConfig(name="human", algorithm="human"),))
    with pytest.raises(ValidationError):
        RaceConfig(racers=(DriverConfig(name="same"), DriverConfig(name="same")))
    with pytest.raises(ValidationError):
        RaceConfig(racers=tuple(DriverConfig(name=str(i)) for i in range(17)))
    with pytest.raises(ValidationError):
        RaceConfig(output=Path("/tmp/outside"))
    with pytest.raises(ValidationError):
        RaceConfig(output=ROOT / "results")
    with pytest.raises(ValidationError):
        RaceConfig(seconds=math.nan)
    with pytest.raises(ValidationError):
        RaceConfig(mode="live", follow="AI", racers=(DriverConfig(name="human", algorithm="human"),
                                                     DriverConfig(name="AI")))


def test_live_cli_overrides_apply_before_human_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_file = tmp_path / "human.json"
    config_file.write_text('{"racers": [{"name": "human", "algorithm": "human"}]}')
    received: list[RaceConfig] = []

    def run(config: RaceConfig) -> RaceResult:
        received.append(config)
        return RaceResult(seed=config.seed, steps=0, simulated_seconds=0, reason="finished", racers=())

    monkeypatch.setattr(sys, "argv", ["racing-session", "--config", str(config_file), "--mode", "live"])
    monkeypatch.setattr(racing.helpers.session, "run_session", run)
    assert racing.helpers.session.main() == 0
    assert received[0].mode == "live"
    assert received[0].racers[0].algorithm == "human"


@given(st.floats(allow_nan=False, allow_infinity=False),
       st.floats(allow_nan=False, allow_infinity=False),
       st.floats(allow_nan=False, allow_infinity=False))
def test_action_bounds(steer: float, throttle: float, brake: float) -> None:
    valid = -1 <= steer <= 1 and 0 <= throttle <= 1 and 0 <= brake <= 1
    if valid:
        assert Action(steer, throttle, brake).steer == steer
    else:
        with pytest.raises(ValueError):
            Action(steer, throttle, brake)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_actions(value: float) -> None:
    with pytest.raises(ValueError):
        Action(throttle=value)


def test_physics_reset_and_close() -> None:
    with Simulator(DATA) as simulator:
        first = simulator.reset()
        accelerated = simulator.step(Action(throttle=1))
        assert accelerated.speed > first.speed
        assert simulator.reset() == first
        behind = simulator.reset(-6.99)
        assert behind.progress == pytest.approx(first.lap_length - 6.99, abs=0.02)
        assert not behind.running
        simulator.close()
        with pytest.raises(RuntimeError, match="closed"):
            simulator.step(Action())


class Observer:
    def __init__(self) -> None:
        self.seen: list[Observation] = []

    def act(self, observation: Observation) -> Action:
        self.seen.append(observation)
        return Action(throttle=1)


def test_joint_observations_reset_and_action_override() -> None:
    config = RaceConfig(racers=(DriverConfig(name="one", algorithm="brake"),
                                DriverConfig(name="two", algorithm="brake")), seconds=1)
    with RaceEnvironment(config) as environment:
        initial = environment.observations()
        first, second = Observer(), Observer()
        environment.racers[0].driver = first
        environment.racers[1].driver = second
        after = environment.step()
        assert first.seen[0] == initial["one"]
        assert second.seen[0] == initial["two"]
        assert after["one"].time == after["two"].time == DT
        assert len(first.seen[0].opponents) == 1
        assert environment.reset() == initial
        environment.step({"one": Action(throttle=1), "two": Action(brake=1)})
        assert environment.racers[0].state.speed > environment.racers[1].state.speed
        with pytest.raises(ValueError, match="Unknown racers"):
            environment.step({"typo": Action()})


def test_human_actions_and_observation_range() -> None:
    config = RaceConfig(mode="live", opponent_range=1, racers=(
        DriverConfig(name="human", algorithm="human"), DriverConfig(name="AI", algorithm="brake")))
    with RaceEnvironment(config) as environment:
        assert HEADER.unpack_from(encode_frame(environment, 0))[7] == 1
        assert not environment.observations()["human"].opponents
        assert len(environment.observations()["human"].preview) == 5
        with pytest.raises(ValueError, match="Missing human input"):
            environment.step()
        observations = environment.step({"human": Action(throttle=1, automatic=False)})
        assert observations["human"].ego.speed > 0
        assert not observations["human"].ego.automatic


def test_qualifying_rejects_track_limits() -> None:
    config = RaceConfig(fail_on_invalid=True, racers=(DriverConfig(name="car", algorithm="brake"),))
    with RaceEnvironment(config) as environment:
        racer = environment.racers[0]
        racer.state = racer.simulator.reset(station=3000, lane=20)
        environment.step()
        assert environment.done
        assert racer.failure == "track_limits"
        assert not racer.finished


@pytest.mark.parametrize("collisions", ["dnf", "ghost"])
def test_contact_rules(collisions: str) -> None:
    config = RaceConfig.model_validate({"racers": [{"name": "a", "algorithm": "brake"},
                                                    {"name": "b", "algorithm": "brake"}],
                                        "collisions": collisions, "seconds": 0.1})
    with RaceEnvironment(config) as environment:
        assert not car_contact(environment.racers[0].state, environment.racers[1].state)
        environment.racers[1].state = environment.racers[1].simulator.reset()
        assert car_contact(environment.racers[0].state, environment.racers[1].state)
        environment.step()
        if collisions == "dnf":
            assert environment.done
            assert all(racer.failure == "car_contact" and racer.contacts == 1 for racer in environment.racers)
        else:
            assert not environment.done
            assert all(not racer.failure for racer in environment.racers)


@given(st.floats(-10, 10), st.floats(-10, 10), st.floats(-math.pi, math.pi))
def test_contact_is_symmetric(x: float, y: float, heading: float) -> None:
    # A fixed wire snapshot also checks the field count consumed by the Python decoder.
    state = CarState(x=0, y=0, vx=0, vy=0, heading=0, speed=0, lateral_speed=0, yaw_rate=0,
                     rpm=0, gear=1, steer_angle=0, wheel_spin=0, elevation=0, grounded=True, pitch=0, roll=0,
                     shift_timer=0, shift_reject_timer=0, lap_seconds=0, last_seconds=0, best_seconds=0,
                     running=True, invalid=False, last_valid=False, next_gate=1, completed_laps=0,
                     previous_station=0, steer=0, throttle=0, brake=0, automatic=True, barrier_contact=False,
                     on_track=True, pit_overspeed=False, station=0, lane=0, grip=1, progress=0,
                     lap_length=5891, pit_limit=0)
    other = replace(state, x=x, y=y, heading=heading)
    assert car_contact(state, other) == car_contact(other, state)


def test_custom_policy_and_timeout(tmp_path: Path) -> None:
    output = tmp_path / "episode"
    config = RaceConfig(racers=(DriverConfig(name="custom", algorithm="racing.algorithms.hill_climb:make_driver",
                                            parameters={"headway": 1.0}),), seconds=0.05, output=output)
    seen: list[int] = []
    result = run_session(config, lambda environment: seen.append(environment.steps))
    assert seen == list(range(1, 7))
    assert result.steps == 6
    assert result.reason == "timeout"
    assert result.racers[0].failure == "timeout"
    assert result.racers[0].distance_metres > 0
    assert (output / "custom.csv").read_text().startswith("time_s,lap,")
    assert (output / "results.json").is_file()
    with pytest.raises(ValueError, match="empty output"):
        run_session(config)


def test_live_protocol_and_fragmented_messages() -> None:
    with RaceEnvironment(RaceConfig(racers=(DriverConfig(name="car", algorithm="brake"),))) as environment:
        data = encode_frame(environment, 0)
        assert HEADER.unpack_from(data) == (MAGIC, VERSION, 1, 0, 3, 0, 0, 0)
        assert data[HEADER.size:HEADER.size + NAME_BYTES].rstrip(b"\0") == b"car"
        frame = struct.unpack_from(f"<{STATE_FIELDS}d", data, HEADER.size + NAME_BYTES)
        assert frame[0] == environment.racers[0].state.x
        assert frame[34] == environment.racers[0].state.station
    left, right = socket.socketpair()
    with left, right:
        packet = INPUT.pack(0.3, 0.7, 0.0, 1, 1, 0, 0)
        left.sendall(packet[:13])
        left.sendall(packet[13:])
        controls = decode_input(receive_exact(right, INPUT.size))
        assert controls.throttle == 0.7
        assert controls.shift_up
        left.close()
        with pytest.raises(ConnectionError):
            receive_exact(right, 1)
    with pytest.raises(ValueError):
        decode_input(INPUT.pack(0, 0, 0, 2, 0, 0, 0))
    with pytest.raises(ValidationError):
        decode_input(INPUT.pack(math.nan, 0, 0, 1, 0, 0, 0))


def test_human_start_gate_and_pause_preserve_controls_and_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from collections.abc import Iterator
    from contextlib import contextmanager

    from racing.helpers import session
    from racing.helpers.config import HumanInput
    from racing.helpers.racing_dataclasses import Action, Observation

    config = RaceConfig(
        mode="live", wait_for_human=True, seconds=0.1, output=tmp_path / "human",
        racers=(DriverConfig(name="human", algorithm="human"), DriverConfig(name="AI", algorithm="brake")),
    )
    exchanges: list[int] = []
    actions: list[Action] = []
    clock = [0.0]
    controls = (
        (5.0, 0.0, False, False),
        (5.0, 1.0, True, False),
        (1 / 30, 1.0, False, True),
        (100.0, 1.0, True, False),
        (1 / 30, 1.0, False, False),
        (1 / 30, 1.0, False, False),
        (1 / 30, 1.0, False, False),
    )

    class ScriptedLive:
        from racing.helpers.racing_dataclasses import ExchangeTimings

        last_timing = ExchangeTimings()

        def exchange(self, environment: RaceEnvironment) -> HumanInput:
            delay, throttle, paused, shift_up = controls[len(exchanges)]
            exchanges.append(environment.steps)
            clock[0] += delay
            return HumanInput(
                steer=0.2, throttle=throttle, brake=0, automatic=False,
                shift_up=shift_up, shift_down=False, paused=paused,
            )

    @contextmanager
    def live(config: RaceConfig) -> Iterator[ScriptedLive]:
        yield ScriptedLive()

    original_step = RaceEnvironment.step

    def step(environment: RaceEnvironment, supplied: dict[str, Action] | None = None) -> dict[str, Observation]:
        assert supplied is not None
        actions.append(supplied["human"])
        return original_step(environment, supplied)

    monkeypatch.setattr(session, "LiveSession", live)
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(RaceEnvironment, "step", step)
    result = run_session(config)
    assert result.steps == 12
    assert exchanges == [0, 0, 0, 4, 4, 8, 12]
    assert len(actions) == 12
    assert all(action.throttle == 1 and action.steer == 0.2 for action in actions)
    assert actions[0].shift_up and not any(action.shift_up for action in actions[1:])
    resources = json.loads((config.output / "resources.json").read_text())
    assert resources["compute_frame_ms"]["count"] == 3
    assert resources["live_update_interval_ms"]["count"] == 1
    assert resources["live_update_interval_ms"]["max"] == pytest.approx(1000 / 30)
    with pytest.raises(ValidationError, match="requires a human"):
        RaceConfig(wait_for_human=True)


def test_send_pacer_absorbs_work_and_rebases_after_a_missed_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from racing.helpers.live import FramePacer

    clock = [0.0]
    sleeps: list[float] = []

    def sleep(delay: float) -> None:
        sleeps.append(delay)
        clock[0] += delay

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", sleep)
    pacer = FramePacer()
    assert pacer.wait() == (0.0, 0.0)
    clock[0] += 0.010
    delay, late = pacer.wait()
    assert delay == pytest.approx((1 / 30 - 0.010) * 1000)
    assert late == pytest.approx(0)
    clock[0] += 0.120
    delay, late = pacer.wait()
    assert delay == 0
    assert late > 33
    delay, late = pacer.wait()
    assert delay == pytest.approx(1000 / 30)
    assert late == pytest.approx(0)
    assert all(value > 0 for value in sleeps)


def test_gc_monitor_records_collections_and_restores_callbacks() -> None:
    import gc

    from racing.helpers.timing import monitor_gc

    before = list(gc.callbacks)
    with monitor_gc() as timings:
        cycle: list[object] = []
        cycle.append(cycle)
        del cycle
        gc.collect(2)
        assert timings.collections >= 1
        assert timings.generation_two >= 1
        assert timings.elapsed_ms >= 0
    assert gc.callbacks == before


def test_environment_timings_cover_work_without_changing_state() -> None:
    config = RaceConfig(racers=(DriverConfig(name="car", algorithm="brake"),))
    with RaceEnvironment(config) as environment:
        environment.step()
        timing = environment.last_timing
        parts = (timing.observations_ms, timing.controllers_ms, timing.physics_ms,
                 timing.bookkeeping_ms, timing.contacts_ms)
        assert all(value >= 0 for value in parts)
        assert timing.wall_ms >= sum(parts)
        assert timing.cpu_ms >= 0
        assert environment.racers[0].state.speed == 0
