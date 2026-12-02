import math
import time
from contextlib import AbstractContextManager, ExitStack
from types import TracebackType
from typing import Self

from racing.helpers.config import DriverResult, LapResult, RaceConfig, RaceResult
from racing.helpers.drivers import TrajectoryDriver, create_driver
from racing.helpers.racing_dataclasses import (
    Action,
    CarState,
    Observation,
    Opponent,
    PolicyContext,
    Racer,
    StepTimings,
    TrackPoint,
)
from racing.helpers.simulator import Simulator

DT = 1.0 / 120.0


def car_contact(a: CarState, b: CarState) -> bool:
    dx, dy = b.x - a.x, b.y - a.y
    if dx * dx + dy * dy > 36 or abs(a.elevation - b.elevation) > 1.5:
        return False
    af = (math.cos(a.heading), math.sin(a.heading))
    ar = (-af[1], af[0])
    bf = (math.cos(b.heading), math.sin(b.heading))
    br = (-bf[1], bf[0])
    half_length, half_width = 83.6 / 34.0, 34.4 / 34.0
    for nx, ny in (af, ar, bf, br):
        extent = half_length * (abs(nx * af[0] + ny * af[1]) + abs(nx * bf[0] + ny * bf[1]))
        extent += half_width * (abs(nx * ar[0] + ny * ar[1]) + abs(nx * br[0] + ny * br[1]))
        if abs(dx * nx + dy * ny) >= extent:
            return False
    return True


class RaceEnvironment(AbstractContextManager["RaceEnvironment"]):
    """Synchronous 120 Hz environment. All policies observe the same pre-step state."""

    def __init__(self, config: RaceConfig, simulators: tuple[Simulator, ...] | None = None) -> None:
        if simulators is not None and len(simulators) != len(config.racers):
            raise ValueError("Provide one simulator per racer")
        self._simulators = simulators
        self.config = config
        self._stack = ExitStack()
        self.racers: list[Racer] = []
        self.track: tuple[TrackPoint, ...] = ()
        self.steps = 0
        self.last_timing = StepTimings()
        self.reason = "running"
        self._closed = False
        try:
            self.reset()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()
        self._closed = True

    def reset(self) -> dict[str, Observation]:
        if self._closed:
            raise RuntimeError("Environment is closed")
        self._stack.close()
        self.racers.clear()
        self.steps = 0
        self.reason = "running"
        try:
            for index, config in enumerate(self.config.racers):
                simulator = self._simulators[index] if self._simulators is not None else (
                    self._stack.enter_context(Simulator(self.config.data)))
                if index == 0:
                    length = simulator.state().lap_length
                    self.track = tuple(TrackPoint(i * length / 1024, *sample)
                                       for i, sample in enumerate(simulator.samples(1024)))
                state = simulator.reset(0.01 - index * 7.0)
                context = PolicyContext(config.name, (self.config.seed + index) % 4294967296,
                                        state.lap_length, self.track, self.config.data)
                driver = create_driver(config, context)
                self.racers.append(Racer(config.name, config.algorithm, simulator, driver, state, []))
        except BaseException:
            self._stack.close()
            raise
        return self.observations()

    @property
    def done(self) -> bool:
        return self.reason != "running"

    def observations(self) -> dict[str, Observation]:
        result: dict[str, Observation] = {}
        for racer in self.racers:
            state = racer.state
            opponents = tuple(Opponent(other.name, other.state) for other in self.racers
                              if other is not racer and not other.failure and not other.finished
                              and math.hypot(state.x - other.state.x, state.y - other.state.y)
                              <= self.config.opponent_range)
            preview = tuple(self.track[int((state.station + distance) % state.lap_length /
                                           state.lap_length * len(self.track))]
                            for distance in (0, 10, 25, 50, 100))
            result[racer.name] = Observation(self.steps * DT, DT, state, opponents, preview)
        return result

    def step(self, actions: dict[str, Action] | None = None) -> dict[str, Observation]:
        if self._closed:
            raise RuntimeError("Environment is closed")
        if self.done:
            raise RuntimeError("Episode has ended; reset before stepping")
        began_step, began_cpu = time.perf_counter(), time.thread_time()
        timing = StepTimings()
        supplied = actions or {}
        unknown = supplied.keys() - {racer.name for racer in self.racers}
        if unknown:
            raise ValueError(f"Unknown racers in actions: {sorted(unknown)}")
        began = time.perf_counter()
        observations = self.observations()
        timing.observations_ms += (time.perf_counter() - began) * 1000
        began = time.perf_counter()
        controls: dict[str, Action] = {}
        for racer in self.racers:
            if racer.failure or racer.finished:
                continue
            if racer.algorithm == "human" and racer.name not in supplied:
                raise ValueError(f"Missing human input for {racer.name}")
            control = supplied[racer.name] if racer.name in supplied else racer.driver.act(observations[racer.name])
            if not isinstance(control, Action):
                raise TypeError(f"{racer.name}: act must return an Action")
            controls[racer.name] = control
        timing.controllers_ms = (time.perf_counter() - began) * 1000
        for racer in self.racers:
            if racer.name not in controls:
                continue
            previous = racer.state
            began = time.perf_counter()
            racer.state = racer.simulator.step(controls[racer.name])
            timing.physics_ms += (time.perf_counter() - began) * 1000
            began = time.perf_counter()
            state = racer.state
            movement = (state.progress - previous.progress + state.lap_length / 2) % state.lap_length
            movement -= state.lap_length / 2
            racer.distance += movement
            racer.elapsed = (self.steps + 1) * DT
            if isinstance(racer.driver, TrajectoryDriver):
                x, y, _ = racer.driver.sample(state.progress)
                racer.tracking_error = math.hypot(state.x - x, state.y - y)
                racer.maximum_tracking_error = max(racer.maximum_tracking_error, racer.tracking_error)
            if state.completed_laps > previous.completed_laps:
                racer.laps.append(LapResult(seconds=state.last_seconds, valid=state.last_valid))
            if not state.on_track and self.config.fail_on_invalid:
                racer.failure = "track_limits"
            elif state.barrier_contact and self.config.fail_on_invalid:
                racer.failure = "barrier_contact"
            elif state.pit_overspeed and self.config.fail_on_invalid:
                racer.failure = "pit_overspeed"
            elif state.invalid and self.config.fail_on_invalid:
                racer.failure = "invalid_progress"
            if racer.distance - racer.last_progress > 0.25:
                racer.last_progress = racer.distance
                racer.stalled_steps = 0
            else:
                racer.stalled_steps += 1
            if racer.stalled_steps > 120 * 10 and self.config.fail_on_invalid:
                racer.failure = "stalled"
            if racer.failure:
                racer.failure_station = state.progress
            timing.bookkeeping_ms += (time.perf_counter() - began) * 1000
        began = time.perf_counter()
        if self.config.collisions == "dnf":
            active = [racer for racer in self.racers if not racer.finished and not racer.failure]
            for i, first in enumerate(active):
                for second in active[i + 1:]:
                    if car_contact(first.state, second.state):
                        for racer in (first, second):
                            racer.contacts += 1
                            racer.failure = "car_contact"
                            racer.failure_station = racer.state.progress
        timing.contacts_ms = (time.perf_counter() - began) * 1000
        began = time.perf_counter()
        for racer in self.racers:
            if not racer.failure and len(racer.laps) >= self.config.laps:
                racer.finished = True
        self.steps += 1
        if all(racer.finished or racer.failure for racer in self.racers):
            self.reason = "finished"
        elif self.steps * DT >= self.config.seconds:
            self.reason = "timeout"
            for racer in self.racers:
                if not racer.finished and not racer.failure:
                    racer.failure = "timeout"
                    racer.failure_station = racer.state.progress
        timing.bookkeeping_ms += (time.perf_counter() - began) * 1000
        began = time.perf_counter()
        result = self.observations()
        timing.observations_ms += (time.perf_counter() - began) * 1000
        timing.wall_ms = (time.perf_counter() - began_step) * 1000
        timing.cpu_ms = (time.thread_time() - began_cpu) * 1000
        self.last_timing = timing
        return result

    def result(self) -> RaceResult:
        return RaceResult(seed=self.config.seed, steps=self.steps, simulated_seconds=self.steps * DT,
                          reason=self.reason, racers=tuple(DriverResult(
                              name=racer.name, algorithm=racer.algorithm, laps=tuple(racer.laps),
                              finished=racer.finished, failure=racer.failure, elapsed_seconds=racer.elapsed,
                              distance_metres=racer.distance, contact_count=racer.contacts) for racer in self.racers))
