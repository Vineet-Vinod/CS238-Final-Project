import math
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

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
    OpponentForecast,
    TrajectoryBank,
)
from racing.algorithms.discrete_trajectories.recovery import tracking_envelope
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.drivers import clamp
from racing.helpers.line import RacingLineDriver
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext

LATERAL_CLEARANCE = 2.9
ROLLOUT_STEPS = 24


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    line: Path = ROOT / "Content/Data/silverstone.ffline"
    trajectories: int = Field(default=100, ge=4, le=256)
    tolerance: float = Field(default=0.01, gt=0, le=0.1)
    maximum_iterations: int = Field(default=1200, ge=1, le=5000)
    pace: float = Field(default=1.0, ge=0.5, le=1.0)
    dropout: float = Field(default=0, ge=0, le=1)
    measurement_noise: float = Field(default=0, ge=0, le=1)
    observation_range: float = Field(default=160, ge=10, le=500)
    planning: bool = True
    synchronized: bool = False
    leader_scale: float = Field(default=1.0, ge=0.4, le=1)
    traffic_rollout: bool = True
    cooperative: bool = True
    normal_speed_kmh: float = Field(default=400, ge=100, le=400)
    boost_speed_kmh: float = Field(default=400, ge=100, le=400)
    boost_distance: float = Field(default=160, ge=10, le=160)
    initial_line: int = Field(default=0, ge=0, le=255)

    @model_validator(mode="after")
    def validate_speed_caps(self) -> Self:
        if self.boost_speed_kmh < self.normal_speed_kmh:
            raise ValueError("Boost speed must be at least the normal speed")
        if self.initial_line >= self.trajectories:
            raise ValueError("Initial line must be in the trajectory bank")
        return self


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


def collision_risk(
    longitudinal: FloatArray,
    lateral: FloatArray,
    times: FloatArray,
    variance: float,
    age: float,
) -> FloatArray:
    sigma = 3.5 + math.sqrt(variance) + 0.8 * times
    lateral_sigma = 1.2 + 0.2 * age + 0.12 * times
    longitudinal_risk = np.where(
        np.abs(longitudinal) <= 3 * sigma,
        np.exp(np.maximum(-20, -0.5 * longitudinal**2 / sigma**2)),
        0,
    )
    lateral_risk = np.where(
        np.abs(lateral) < LATERAL_CLEARANCE,
        np.exp(-0.5 * lateral**2 / lateral_sigma**2),
        0,
    )
    return np.asarray(longitudinal_risk * np.mean(lateral_risk, axis=0), dtype=np.float64)


class DiscreteDriver(RacingLineDriver):
    def __init__(
        self, bank: TrajectoryBank, options: Options, seed: int, data: Path = ROOT / "Content/Data"
    ) -> None:
        plan = [
            (float(x), float(y), float(speed))
            for (x, y), speed in zip(bank.positions[0], bank.speeds[0], strict=True)
        ]
        super().__init__(bank.policy, plan, bank.tuning, options.pace)
        self.bank = bank
        self.reference_errors = tracking_envelope(options.line.resolve(), data.resolve())
        self.options = options
        self.generator = random.Random(seed)
        self.beliefs: dict[str, Belief] = {}
        self.stats = DecisionStats()
        self.opponent_forecasts: dict[int, OpponentForecast] = {}
        self.source = 0
        self.target = 0
        self.progress = 0.0
        self.last_station = 0.0
        self.switch_start = 0.0
        self.switch_length = 0.0
        self.commit_until = 0.0
        self.next_decision = 0.0 if options.synchronized else (seed % 16) * 0.2 / 16
        self.last_update = 0.0
        self.started = False
        self.yield_to: str | None = None
        self.yield_started = 0.0
        self.yield_cooldown = 0.0
        self.boost_to: str | None = None
        self.boost_until = 0.0
        self.speed_cap = options.normal_speed_kmh / 3.6
        self.traffic_limit = 200.0
        self.collision_limit = 200.0
        self.braking = self.tuning["brakeDeceleration"] / 17 * self.policy.controller.braking_safety
        self.lateral = LATERAL_ACCELERATION
        self.braking_speeds = np.linspace(0, 120, 481)
        ratio = np.clip(
            self.braking_speeds * 17 / self.tuning["maxForwardSpeed"] / self.tuning["brakeFullEffectSpeed"],
            0,
            1,
        )
        fade = ratio**2 * (3 - 2 * ratio)
        scale = (
            self.tuning["brakeLowSpeedScale"]
            + (1 - self.tuning["brakeLowSpeedScale"]) * fade ** self.tuning["brakeSpeedCurveExponent"]
        )
        density = self.braking_speeds / (self.braking * scale)
        self.braking_distances = np.concatenate(
            (np.zeros(1), np.cumsum((density[:-1] + density[1:]) * 0.125))
        )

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
            return x, y, min(speed * self.pace, self.speed_cap, self.traffic_limit)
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
        sample = int(station % self.policy.lap_length / self.policy.lap_length * self.bank.curvature.shape[1])
        reference = self.tuning["maxForwardSpeed"] / 17
        grip = self.lateral * self.policy.controller.lateral_safety
        denominator = curvature - grip * DOWNFORCE_GAIN / reference**2
        if denominator > 0.00001:
            speed = min(speed, math.sqrt(grip / denominator) * self.policy.nodes[sample].speed_scale)
        return x, y, min(speed * self.pace, self.speed_cap, self.traffic_limit)

    def update_beliefs(self, observation: Observation) -> None:
        dt = observation.time - self.last_update
        self.last_update = observation.time
        count = self.options.trajectories
        mixing = 1 - math.exp(-0.05 * dt)
        for belief in self.beliefs.values():
            lines = np.arange(count, dtype=np.int64)
            before = lookup(self.bank.offsets, lines, np.full(count, belief.station), self.policy.lap_length)
            belief.station += belief.speed * dt
            after = lookup(self.bank.offsets, lines, np.full(count, belief.station), self.policy.lap_length)
            belief.lane += float(np.dot(belief.probabilities, after - before))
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
            station = state.station + self.generator.uniform(-0.8, 0.8) * self.options.measurement_noise
            speed = max(0.0, state.speed + self.generator.uniform(-0.5, 0.5) * self.options.measurement_noise)
            lane = state.lane + self.generator.uniform(-0.3, 0.3) * self.options.measurement_noise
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

    def update_pace(self, observation: Observation, dt: float) -> None:
        car = observation.ego
        nearby = {
            name: signed_distance(belief.station, car.station, car.lap_length)
            for name, belief in self.beliefs.items()
            if belief.age <= 1
        }
        if self.yield_to is not None:
            opponent = nearby.get(self.yield_to)
            if opponent is None or opponent > 12 or observation.time - self.yield_started > 18:
                self.yield_to = None
                self.yield_cooldown = observation.time + 10
        elif (
            self.options.leader_scale < 1
            and observation.time >= self.yield_cooldown
            and car.speed > 12
            and not any(0 < gap < 90 for gap in nearby.values())
        ):
            behind = [(abs(gap), name) for name, gap in nearby.items() if -80 < gap < -18]
            if behind:
                self.yield_to = min(behind)[1]
                self.yield_started = observation.time
                self.stats.yields += 1
        desired = self.options.pace * (self.options.leader_scale if self.yield_to is not None else 1)
        self.pace += clamp(desired - self.pace, -0.10 * dt, 0.08 * dt)
        if self.yield_to is not None:
            self.stats.yield_seconds += dt

    def opponent_motion(self, belief: Belief, future: float | FloatArray) -> tuple[FloatArray, FloatArray]:
        key = id(belief)
        if key not in self.opponent_forecasts:
            stations = np.empty(ROLLOUT_STEPS + 1)
            speeds = np.empty_like(stations)
            stations[0], speeds[0] = belief.station, belief.speed
            lines = belief.sample_lines()
            behind = signed_distance(belief.station, self.last_station, self.policy.lap_length) < 0
            allowance = self.options.boost_speed_kmh if behind else self.options.normal_speed_kmh
            cap = max(belief.speed, allowance / 3.6)
            for step in range(ROLLOUT_STEPS):
                targets = lookup(
                    self.bank.speeds, lines, np.full(len(lines), stations[step]), self.policy.lap_length
                )
                target = min(cap, float(np.mean(targets)))
                speeds[step + 1] = speeds[step] + clamp(
                    target - speeds[step], -self.braking * 0.6 * 0.25, 6 * 0.25
                )
                stations[step + 1] = stations[step] + (speeds[step] + speeds[step + 1]) * 0.125
            self.opponent_forecasts[key] = OpponentForecast(stations, speeds)
        forecast = self.opponent_forecasts[key]
        times = np.arange(ROLLOUT_STEPS + 1) * 0.25
        return np.asarray(np.interp(future, times, forecast.stations)), np.asarray(
            np.interp(future, times, forecast.speeds)
        )

    def opponent_lanes(self, belief: Belief, stations: FloatArray, future: float | FloatArray) -> FloatArray:
        particles = belief.sample_lines()
        shape = (len(particles),) + (1,) * stations.ndim
        alternatives = lookup(
            self.bank.offsets, particles.reshape(shape), stations[None, ...], self.policy.lap_length
        )
        current = lookup(
            self.bank.offsets, particles, np.full(len(particles), belief.station), self.policy.lap_length
        )
        fraction = np.clip(np.asarray(future) / 2, 0, 1)
        weight = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
        alternatives += (belief.lane - current).reshape(shape) * (1 - weight)
        alternatives += np.clip(belief.lateral_speed * np.asarray(future), -2, 2)
        return alternatives

    def traffic_speed(
        self,
        stations: FloatArray,
        lanes: FloatArray,
        speeds: FloatArray,
        future: float = 0.0,
        age: float = 0.0,
        observation: Observation | None = None,
    ) -> FloatArray:
        limit = np.full_like(stations, 200.0)
        visible = (
            {opponent.name: opponent.state for opponent in observation.opponents}
            if observation is not None and self.options.dropout == 0 and self.options.measurement_noise == 0
            else {}
        )
        for name, belief in self.beliefs.items():
            if belief.age + age > 2:
                continue
            state = visible.get(name)
            measurement_age = belief.age + age
            if (
                observation is not None
                and state is not None
                and math.hypot(state.x - observation.ego.x, state.y - observation.ego.y)
                <= self.options.observation_range
            ):
                belief = replace(belief, station=state.station, speed=state.speed, lane=state.lane, age=0)
                measurement_age = 0.0
                predicted, opponent_speed = np.asarray(state.station), np.asarray(state.speed)
            else:
                predicted, opponent_speed = self.opponent_motion(belief, future + age)
            gap = (predicted - stations + self.policy.lap_length / 2) % self.policy.lap_length
            gap -= self.policy.lap_length / 2
            alternatives = self.opponent_lanes(belief, stations, future + measurement_age)
            blocking = np.mean(np.abs(alternatives - lanes) < LATERAL_CLEARANCE, axis=0) >= 0.18
            active = blocking & (gap > 0) & (gap < 100)
            buffer = 5.2 if self.boost_to is not None else 8.0
            clearance = np.maximum(0, gap - buffer - 2 * math.sqrt(belief.variance))
            reaction = (0.05 if self.boost_to is not None else 0.2) + measurement_age
            stopping = np.interp(opponent_speed, self.braking_speeds, self.braking_distances)
            safe = np.interp(
                clearance + stopping,
                self.braking_distances + reaction * self.braking_speeds,
                self.braking_speeds,
            )
            target = safe
            if self.boost_to is None:
                target = np.minimum(safe, np.maximum(0, opponent_speed + (clearance - 0.7 * speeds) * 0.6))
            limit = np.minimum(limit, np.where(active, target, 200))
        return limit

    def terminal_traffic_penalty(
        self, stations: FloatArray, lanes: FloatArray, free_speeds: FloatArray, future: float
    ) -> FloatArray:
        penalty = np.zeros_like(stations)
        advantage = (self.options.boost_speed_kmh - self.options.normal_speed_kmh) / 3.6
        for belief in self.beliefs.values():
            if belief.age > 2:
                continue
            predicted, opponent_speed = self.opponent_motion(belief, future)
            gap = (predicted - stations + self.policy.lap_length / 2) % self.policy.lap_length
            gap -= self.policy.lap_length / 2
            alternatives = self.opponent_lanes(belief, stations, future)
            blocked = np.mean(np.abs(alternatives - lanes) < LATERAL_CLEARANCE, axis=0)
            closing = np.minimum(np.maximum(0, free_speeds - opponent_speed), advantage)
            desired_gap = 5.2 + 2 * math.sqrt(belief.variance) + 0.05 * free_speeds
            catch_time = np.maximum(0, gap - desired_gap) / np.maximum(0.1, closing)
            lost_progress = DISCOUNT_SECONDS * closing * np.exp(-catch_time / DISCOUNT_SECONDS)
            penalty = np.maximum(
                penalty,
                np.where(
                    (gap > 0) & (gap < self.options.observation_range), blocked * lost_progress * 0.04, 0
                ),
            )
        return penalty

    def update_speed_cap(self, observation: Observation, dt: float) -> None:
        gaps = {
            name: signed_distance(belief.station, observation.ego.station, observation.ego.lap_length)
            for name, belief in self.beliefs.items()
            if belief.age <= 1
        }
        if self.boost_to is not None:
            gap = gaps.get(self.boost_to)
            if (gap is not None and gap < -12) or observation.time > self.boost_until:
                self.boost_to = None
            elif gap is not None and 0 < gap < self.options.boost_distance:
                self.boost_until = observation.time + 12
        if self.boost_to is None and self.options.boost_speed_kmh > self.options.normal_speed_kmh:
            ahead = [(gap, name) for name, gap in gaps.items() if 0 < gap < self.options.boost_distance]
            if ahead:
                self.boost_to = min(ahead)[1]
                self.boost_until = observation.time + 12
                self.stats.boosts += 1
        desired = self.options.boost_speed_kmh if self.boost_to is not None else self.options.normal_speed_kmh
        self.speed_cap += clamp(desired / 3.6 - self.speed_cap, -2 * dt, 10 * dt)
        if self.boost_to is not None:
            self.stats.boost_seconds += dt

    def forecast(
        self, observation: Observation, targets: IntArray, length: float
    ) -> tuple[FloatArray, FloatArray]:
        car = observation.ego
        stations = np.empty((len(targets), ROLLOUT_STEPS), dtype=np.float64)
        lanes = np.empty_like(stations)
        current = np.full(len(targets), car.station, dtype=np.float64)
        speeds = np.full(len(targets), car.speed, dtype=np.float64)
        for step in range(ROLLOUT_STEPS):
            source_speed = lookup(
                self.bank.speeds, np.full(len(targets), self.source, dtype=np.int64), current, car.lap_length
            )
            target_speed = np.minimum(
                lookup(self.bank.speeds, targets, current, car.lap_length) * self.pace, self.speed_cap
            )
            weight = np.clip((current - car.station) / length, 0, 1)
            weight = weight**3 * (10 + weight * (-15 + 6 * weight))
            target_speed = np.where(
                weight < 1, np.minimum(target_speed, source_speed * self.pace), target_speed
            )
            origin = lookup(
                self.bank.offsets, np.full(len(targets), self.source, dtype=np.int64), current, car.lap_length
            )
            destination = lookup(self.bank.offsets, targets, current, car.lap_length)
            lane = origin + (destination - origin) * weight
            if self.options.traffic_rollout:
                target_speed = np.minimum(
                    target_speed, self.traffic_speed(current, lane, speeds, step * 0.25)
                )
            ratio = np.clip(
                speeds * 17 / self.tuning["maxForwardSpeed"] / self.tuning["brakeFullEffectSpeed"], 0, 1
            )
            fade = ratio**2 * (3 - 2 * ratio)
            brake_scale = (
                self.tuning["brakeLowSpeedScale"]
                + (1 - self.tuning["brakeLowSpeedScale"]) * fade ** self.tuning["brakeSpeedCurveExponent"]
            )
            updated = speeds + np.clip(target_speed - speeds, -self.braking * brake_scale * 0.25, 6 * 0.25)
            current += (speeds + updated) * 0.125
            speeds = updated
            stations[:, step] = current
            weight = np.clip((current - car.station) / length, 0, 1)
            weight = weight**3 * (10 + weight * (-15 + 6 * weight))
            origin = lookup(
                self.bank.offsets, np.full(len(targets), self.source, dtype=np.int64), current, car.lap_length
            )
            destination = lookup(self.bank.offsets, targets, current, car.lap_length)
            lanes[:, step] = origin + (destination - origin) * weight
        return stations, lanes

    def decide(self, observation: Observation) -> None:
        began = time.perf_counter()
        cpu_began = time.process_time()
        dt = observation.time - self.last_update
        self.update_beliefs(observation)
        self.opponent_forecasts.clear()
        self.update_pace(observation, dt)
        self.update_speed_cap(observation, dt)
        if self.options.planning and self.source == self.target and observation.time >= self.commit_until:
            bank = self.bank
            car = observation.ego
            samples = bank.offsets.shape[1]
            sample = int(car.station % car.lap_length * samples / car.lap_length)
            future_sample = int((car.station + 80) % car.lap_length * samples / car.lap_length)
            ranked = np.argsort(bank.values[:, future_sample])[-5:]
            candidates = {int(target) for target in bank.candidates[self.source, sample]}
            candidates.update(int(target) for target in ranked)
            pass_sample = int(
                (car.station + max(60, car.speed * 2)) % car.lap_length * samples / car.lap_length
            )
            candidates.add(int(np.argmin(bank.offsets[:, pass_sample])))
            candidates.add(int(np.argmax(bank.offsets[:, pass_sample])))
            targets = np.array(sorted(candidates), dtype=np.int64)
            times = np.arange(1, ROLLOUT_STEPS + 1, dtype=np.float64)[None, :] * 0.25
            length = max(60.0, car.speed * 2)
            duration = length / max(8, car.speed)
            lateral_change = np.abs(bank.offsets[targets, sample] - bank.offsets[self.source, sample])
            reference = self.tuning["maxForwardSpeed"] / 17
            available = self.lateral * (1 + DOWNFORCE_GAIN * car.speed**2 / reference**2)
            used = car.speed**2 * bank.curvature[self.source, sample]
            feasible = used + 5.77 * lateral_change / duration**2 <= available * 0.92
            x, y = self.path(car.station)
            before = self.path(car.station - 4)
            after = self.path(car.station + 4)
            heading = math.atan2(after[1] - before[1], after[0] - before[0])
            aligned = abs(math.atan2(math.sin(heading - car.heading), math.cos(heading - car.heading))) < 0.08
            feasible &= math.hypot(car.x - x, car.y - y) < 1 and aligned
            traffic_ahead = any(
                belief.age <= 2 and 0 < signed_distance(belief.station, car.station, car.lap_length) < 160
                for belief in self.beliefs.values()
            )
            space_for = None
            if (
                self.options.cooperative
                and self.boost_to is None
                and self.options.boost_speed_kmh > self.options.normal_speed_kmh
            ):
                trailers = [
                    (abs(signed_distance(belief.station, car.station, car.lap_length)), name)
                    for name, belief in self.beliefs.items()
                    if belief.age <= 1
                    and -80 < signed_distance(belief.station, car.station, car.lap_length) < -10
                ]
                if trailers:
                    space_for = min(trailers)[1]
            passing_enabled = (
                self.options.boost_speed_kmh > self.options.normal_speed_kmh or self.options.leader_scale < 1
            )
            if (not traffic_ahead or not passing_enabled) and space_for is None:
                feasible &= bank.validated_laps[targets] < bank.validated_laps[self.source] - 0.05
            feasible |= targets == self.source
            stations, lanes = self.forecast(observation, targets, length)
            risks = np.zeros_like(stations)
            opportunities = np.zeros_like(stations)
            for name, belief in self.beliefs.items():
                if belief.age > 4:
                    continue
                predicted, _ = self.opponent_motion(belief, times)
                longitudinal = (
                    predicted - stations + car.lap_length / 2
                ) % car.lap_length - car.lap_length / 2
                lateral = self.opponent_lanes(belief, stations, times) - lanes
                risks += collision_risk(longitudinal, lateral, times, belief.variance, belief.age)
                if name == self.boost_to or name == space_for:
                    free_speeds = np.minimum(
                        lookup(bank.speeds, targets[:, None], stations, car.lap_length) * self.pace,
                        self.speed_cap,
                    )
                    advantage = np.maximum(0, free_speeds - self.options.normal_speed_kmh / 3.6)
                    if name == space_for:
                        advantage = np.full_like(
                            stations, (self.options.boost_speed_kmh - self.options.normal_speed_kmh) / 3.6
                        )
                    clear = np.mean(np.abs(lateral) >= LATERAL_CLEARANCE, axis=0)
                    opportunities += (
                        advantage * clear * (np.abs(longitudinal) < self.options.observation_range)
                    )
            discount = np.exp(-times / DISCOUNT_SECONDS)
            terminal = lookup(bank.values, targets, stations[:, -1], car.lap_length)
            if self.boost_to is not None and self.options.traffic_rollout:
                free_speeds = np.minimum(
                    lookup(bank.speeds, targets, stations[:, -1], car.lap_length) * self.pace, self.speed_cap
                )
                terminal -= self.terminal_traffic_penalty(
                    stations[:, -1], lanes[:, -1], free_speeds, ROLLOUT_STEPS * 0.25
                )
            scores = (stations[:, -1] - car.station) * 0.04 + discount[0, -1] * terminal
            scores -= np.sum(np.minimum(1, risks) * discount * 45 * 0.25, axis=1)
            scores += np.sum(opportunities * discount * 0.04 * 0.25, axis=1)
            scores += (targets == self.source) * 0.05
            scores[~feasible] = -np.inf
            target = int(targets[int(np.argmax(scores))])
            if target != self.source:
                self.target = target
                self.switch_start = self.progress
                self.switch_length = length
                if space_for is not None:
                    self.stats.space_events += 1
                if self.boost_to is not None or space_for is not None:
                    self.commit_until = observation.time + ROLLOUT_STEPS * 0.25
                self.stats.switches += 1
        duration = time.perf_counter() - began
        self.stats.decisions += 1
        self.stats.maximum_seconds = max(self.stats.maximum_seconds, duration)
        self.stats.total_seconds += duration
        self.stats.maximum_cpu_seconds = max(self.stats.maximum_cpu_seconds, time.process_time() - cpu_began)

    def following_speed(self, observation: Observation) -> float:
        car = observation.ego
        limit = self.traffic_speed(
            np.array([car.station]),
            np.array([car.lane]),
            np.array([car.speed]),
            age=observation.time - self.last_update,
            observation=observation,
        )
        allowed_speed = float(limit[0])
        self.collision_limit = allowed_speed
        x, y = self.path(car.station)
        sample = int(car.station % car.lap_length / car.lap_length * len(self.reference_errors))
        # Preserve the qualifying controller's normal corner cutting; recover only excess deviation.
        excess = math.hypot(car.x - x, car.y - y) - self.reference_errors[sample] - 0.3
        if excess > 0:
            allowed_speed = min(allowed_speed, max(10, car.speed - 2 * excess))
            self.stats.recovery_seconds += observation.dt
        return allowed_speed

    def act(self, observation: Observation) -> Action:
        car = observation.ego
        if not self.started:
            self.source = self.options.initial_line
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
        self.traffic_limit = self.following_speed(observation)
        action = super().act(observation)
        excess_speed = car.speed - self.collision_limit
        if excess_speed > 0.5:
            action = replace(action, throttle=0, brake=max(action.brake, clamp(excess_speed / 2)))
        return action


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> DiscreteDriver:
    options = Options.model_validate(parameters)
    bank = build_bank(
        options.line.resolve(),
        context.data.resolve(),
        options.trajectories,
        options.tolerance,
        options.maximum_iterations,
    )
    return DiscreteDriver(bank, options, context.seed, context.data)


def race_config(
    trajectories: int = 100, cars: int = 2, seed: int = 7, seconds: float = 300, planning: bool = True
) -> RaceConfig:
    racers = tuple(
        DriverConfig(
            name=f"car-{index + 1}",
            algorithm="racing.algorithms.discrete_trajectories:make_driver",
            parameters={
                "trajectories": trajectories,
                "pace": 1.0,
                "planning": planning,
            },
        )
        for index in range(cars)
    )
    return RaceConfig(
        racers=racers, laps=1, seed=seed, seconds=seconds, follow=racers[-1].name, fail_on_invalid=True
    )
