import math
import random
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from racing.algorithms.discrete_trajectories.bank import (
    DISCOUNT_SECONDS,
    DOWNFORCE_GAIN,
    LATERAL_ACCELERATION,
    build_bank,
)
from racing.algorithms.discrete_trajectories.discrete_trajectories_dataclasses import (
    Belief,
    DecisionStats,
    FloatArray,
    IntArray,
    TrajectoryBank,
)
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.drivers import clamp
from racing.helpers.line import RacingLineDriver
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    line: Path = ROOT / "Content/Data/silverstone.ffline"
    trajectories: int = Field(default=100, ge=4, le=256)
    tolerance: float = Field(default=0.01, gt=0, le=0.1)
    maximum_iterations: int = Field(default=1200, ge=1, le=5000)
    pace: float = Field(default=0.90, ge=0.5, le=1.0)
    dropout: float = Field(default=0.12, ge=0, le=1)
    observation_range: float = Field(default=160, ge=10, le=500)
    planning: bool = True
    synchronized: bool = False


def blend(fraction: float) -> float:
    t = clamp(fraction)
    return clamp(t**3 * (10 + t * (-15 + 6 * t)))


def signed_distance(first: float, second: float, lap: float) -> float:
    return (first - second + lap / 2) % lap - lap / 2


def lookup(values: FloatArray, lines: IntArray, stations: FloatArray, lap: float) -> FloatArray:
    coordinate = (stations % lap) * values.shape[1] / lap
    first = coordinate.astype(np.int64) % values.shape[1]
    fraction = coordinate - np.floor(coordinate)
    result = values[lines, first] * (1 - fraction) + values[lines, (first + 1) % values.shape[1]] * fraction
    return np.asarray(result, dtype=np.float64)


class DiscreteDriver(RacingLineDriver):
    def __init__(self, bank: TrajectoryBank, options: Options, seed: int) -> None:
        plan = [
            (float(x), float(y), float(speed))
            for (x, y), speed in zip(bank.positions[0], bank.speeds[0], strict=True)
        ]
        super().__init__(bank.policy, plan, bank.tuning, options.pace)
        self.bank = bank
        self.options = options
        self.generator = random.Random(seed)
        self.beliefs: dict[str, Belief] = {}
        self.stats = DecisionStats()
        self.source = 0
        self.target = 0
        self.progress = 0.0
        self.last_station = 0.0
        self.switch_start = 0.0
        self.switch_length = 0.0
        self.next_decision = 0.0 if options.synchronized else (seed % 16) * 0.2 / 16
        self.last_update = 0.0
        self.started = False
        self.braking = self.tuning["brakeDeceleration"] / 17 * self.tuning["brakeLowSpeedScale"] * 0.6
        self.lateral = LATERAL_ACCELERATION

    def fraction(self, station: float) -> float:
        if self.source == self.target:
            return 1.0
        distance = self.progress + signed_distance(station, self.last_station, self.policy.lap_length)
        return blend((distance - self.switch_start) / self.switch_length)

    def path(self, station: float) -> tuple[float, float]:
        a = self.bank.sample(self.source, station)
        if self.source == self.target:
            return a[0], a[1]
        b = self.bank.sample(self.target, station)
        t = self.fraction(station)
        return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t

    def sample(self, station: float) -> tuple[float, float, float]:
        x, y, speed = self.bank.sample(self.source, station)
        if self.source == self.target:
            return x, y, speed * self.pace
        tx, ty, target_speed = self.bank.sample(self.target, station)
        t = self.fraction(station)
        x, y = x + (tx - x) * t, y + (ty - y) * t
        speed = speed if t == 0 else target_speed if t == 1 else min(speed, target_speed)
        before = self.path(station - 4)
        after = self.path(station + 4)
        ax, ay = x - before[0], y - before[1]
        bx, by = after[0] - x, after[1] - y
        curvature = (
            2
            * abs(ax * by - ay * bx)
            / max(0.001, math.hypot(ax, ay) * math.hypot(bx, by) * math.hypot(ax + bx, ay + by))
        )
        reference = self.tuning["maxForwardSpeed"] / 17
        denominator = curvature - self.lateral * 0.72 * DOWNFORCE_GAIN / reference**2
        if denominator > 0.00001:
            speed = min(speed, math.sqrt(self.lateral * 0.72 / denominator))
        return x, y, speed * self.pace

    def update_beliefs(self, observation: Observation) -> None:
        dt = observation.time - self.last_update
        self.last_update = observation.time
        count = self.options.trajectories
        mixing = 1 - math.exp(-0.6 * dt)
        for belief in self.beliefs.values():
            belief.station += belief.speed * dt
            belief.variance = min(2500, belief.variance + dt * (4 + belief.age * 12))
            belief.age += dt
            belief.probabilities *= 1 - mixing
            belief.probabilities += mixing / count
        for opponent in observation.opponents:
            state = opponent.state
            if (
                math.hypot(state.x - observation.ego.x, state.y - observation.ego.y)
                > self.options.observation_range
                or self.generator.random() < self.options.dropout
            ):
                continue
            station = state.station + self.generator.uniform(-0.8, 0.8)
            speed = max(0.0, state.speed + self.generator.uniform(-0.5, 0.5))
            lane = state.lane + self.generator.uniform(-0.3, 0.3)
            if opponent.name not in self.beliefs:
                self.beliefs[opponent.name] = Belief(np.full(count, 1 / count), station, speed, lane)
            belief = self.beliefs[opponent.name]
            measured = clamp((lane - belief.lane) / max(0.05, belief.age), -3, 3)
            belief.lateral_speed = 0.7 * belief.lateral_speed + 0.3 * measured
            gain = belief.variance / (belief.variance + 0.64)
            belief.station += gain * signed_distance(station, belief.station, self.policy.lap_length)
            belief.variance = max(0.1, (1 - gain) * belief.variance)
            belief.speed = 0.25 * belief.speed + 0.75 * speed
            belief.lane = lane
            belief.age = 0
            lanes = lookup(
                self.bank.offsets,
                np.arange(count, dtype=np.int64),
                np.full(count, belief.station),
                self.policy.lap_length,
            )
            belief.probabilities *= np.exp(-0.5 * (lanes - lane) ** 2 / 0.64) + 0.00001
            belief.probabilities /= np.sum(belief.probabilities)

    def decide(self, observation: Observation) -> None:
        began = time.perf_counter()
        cpu_began = time.process_time()
        self.update_beliefs(observation)
        if self.options.planning and self.source == self.target:
            bank = self.bank
            car = observation.ego
            samples = bank.offsets.shape[1]
            sample = int(car.station % car.lap_length * samples / car.lap_length)
            future_sample = int((car.station + 80) % car.lap_length * samples / car.lap_length)
            ranked = np.argsort(bank.values[:, future_sample])[-7:]
            candidates = {int(target) for target in bank.candidates[self.source, sample]}
            candidates.update(int(target) for target in ranked)
            targets = np.array(sorted(candidates), dtype=np.int64)
            times = np.arange(1, 13, dtype=np.float64)[None, :] * 0.25
            length = max(60.0, car.speed * 2)
            duration = length / max(8, car.speed)
            lateral_change = np.abs(bank.offsets[targets, sample] - bank.offsets[self.source, sample])
            reference = self.tuning["maxForwardSpeed"] / 17
            available = self.lateral * (1 + DOWNFORCE_GAIN * car.speed**2 / reference**2)
            used = car.speed**2 * bank.curvature[self.source, sample]
            feasible = used + 5.77 * lateral_change / duration**2 <= available * 0.92
            feasible |= targets == self.source
            speeds = lookup(bank.speeds, targets[:, None], car.station + car.speed * times, car.lap_length)
            speeds = np.minimum(car.speed + 6 * times, speeds * self.pace)
            stations = car.station + (car.speed + speeds) * times * 0.5
            fraction = np.clip((stations - car.station) / length, 0, 1)
            weight = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
            origin = lookup(
                bank.offsets,
                np.full((len(targets), 1), self.source, dtype=np.int64),
                stations,
                car.lap_length,
            )
            destination = lookup(bank.offsets, targets[:, None], stations, car.lap_length)
            lanes = origin + (destination - origin) * weight
            risks = np.zeros_like(stations)
            for belief in self.beliefs.values():
                if belief.age > 4:
                    continue
                longitudinal = (
                    belief.station + belief.speed * times - stations + car.lap_length / 2
                ) % car.lap_length - car.lap_length / 2
                sigma = 3.5 + math.sqrt(belief.variance) + 0.8 * times
                particles = np.minimum(
                    len(belief.probabilities) - 1,
                    np.searchsorted(np.cumsum(belief.probabilities), (np.arange(8) + 0.5) / 8),
                ).astype(np.int64)
                alternatives = lookup(
                    bank.offsets, particles[:, None, None], stations[None, :, :], car.lap_length
                )
                lateral = alternatives + np.clip(belief.lateral_speed * times, -2, 2) - lanes
                lateral_sigma = 1.2 + 0.2 * belief.age + 0.12 * times
                longitudinal_risk = np.where(
                    np.abs(longitudinal) <= 3 * sigma,
                    np.exp(np.maximum(-20, -0.5 * longitudinal**2 / sigma**2)),
                    0,
                )
                risks += longitudinal_risk * np.mean(np.exp(-0.5 * lateral**2 / lateral_sigma**2), axis=0)
            discount = np.exp(-times / DISCOUNT_SECONDS)
            scores = (stations[:, -1] - car.station) * 0.04 + discount[0, -1] * lookup(
                bank.values, targets, stations[:, -1], car.lap_length
            )
            scores -= np.sum(np.minimum(1, risks) * discount * 45 * 0.25, axis=1)
            scores += (targets == self.source) * 0.6
            scores[~feasible] = -np.inf
            target = int(targets[int(np.argmax(scores))])
            if target != self.source:
                self.target = target
                self.switch_start = self.progress
                self.switch_length = length
                self.stats.switches += 1
        duration = time.perf_counter() - began
        self.stats.decisions += 1
        self.stats.maximum_seconds = max(self.stats.maximum_seconds, duration)
        self.stats.total_seconds += duration
        self.stats.maximum_cpu_seconds = max(self.stats.maximum_cpu_seconds, time.process_time() - cpu_began)

    def following_speed(self, observation: Observation) -> float:
        car = observation.ego
        limit = 200.0
        count = self.options.trajectories
        lines = np.arange(count, dtype=np.int64)[:, None]
        stations = car.station + car.speed * np.array([0.0, 0.75, 1.5])
        alternatives = lookup(self.bank.offsets, lines, stations[None, :], car.lap_length)
        sample = int(car.station % car.lap_length * self.bank.offsets.shape[1] / car.lap_length)
        own_lane = self.bank.offsets[self.source, sample] + (
            self.bank.offsets[self.target, sample] - self.bank.offsets[self.source, sample]
        ) * self.fraction(car.station)
        for belief in self.beliefs.values():
            age = belief.age + observation.time - self.last_update
            if age > 2:
                continue
            station = belief.station + belief.speed * (observation.time - self.last_update)
            gap = signed_distance(station, car.station, car.lap_length)
            if not 0 < gap < 100:
                continue
            blocking = float(
                np.sum(belief.probabilities[np.any(np.abs(alternatives - own_lane) < 2.9, axis=1)])
            )
            if blocking < 0.18:
                continue
            clearance = max(0.0, gap - 8 - 2 * math.sqrt(belief.variance))
            safe = math.sqrt(belief.speed**2 * 0.8 + 2 * self.braking * 0.6 * clearance)
            limit = min(limit, safe, belief.speed + (clearance - 0.7 * car.speed) * 0.6)
        return max(0.0, limit)

    def act(self, observation: Observation) -> Action:
        car = observation.ego
        if not self.started:
            sample = int(car.station % car.lap_length * self.bank.offsets.shape[1] / car.lap_length)
            self.source = int(np.argmin(np.abs(self.bank.offsets[:, sample] - car.lane)))
            self.target = self.source
            self.progress = car.station
            self.last_station = car.station
            self.started = True
        self.progress += signed_distance(car.station, self.last_station, car.lap_length)
        self.last_station = car.station
        if self.source != self.target and self.progress >= self.switch_start + self.switch_length:
            self.source = self.target
        if observation.time + 0.000001 >= self.next_decision:
            self.decide(observation)
            self.next_decision = observation.time + 0.2
        action = super().act(observation)
        target_speed = self.following_speed(observation)
        difference = target_speed - car.speed
        return Action(
            action.steer,
            min(action.throttle, clamp(difference / 5)),
            max(action.brake, clamp(-difference / 15)),
        )


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> DiscreteDriver:
    options = Options.model_validate(parameters)
    bank = build_bank(
        options.line.resolve(),
        context.data.resolve(),
        options.trajectories,
        options.tolerance,
        options.maximum_iterations,
    )
    return DiscreteDriver(bank, options, context.seed)


def race_config(
    trajectories: int = 100, cars: int = 12, seed: int = 7, seconds: float = 180, planning: bool = True
) -> RaceConfig:
    racers = tuple(
        DriverConfig(
            name=f"car-{index + 1}",
            algorithm="racing.algorithms.discrete_trajectories:make_driver",
            parameters={
                "trajectories": trajectories,
                "pace": 0.84 + 0.12 * index / max(1, cars - 1),
                "planning": planning,
            },
        )
        for index in range(cars)
    )
    return RaceConfig(
        racers=racers, laps=1, seed=seed, seconds=seconds, follow=racers[-1].name, fail_on_invalid=True
    )
