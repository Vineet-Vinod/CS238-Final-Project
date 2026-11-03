import importlib
import math
from collections.abc import Callable
from typing import Protocol, cast, runtime_checkable

from pydantic import JsonValue

from racing.config import DriverConfig, FollowingOptions, RacingLineOptions
from racing.policy import load, serialize
from racing.racing_dataclasses import Action, Observation, Policy, PolicyContext
from racing.simulator import Simulator


@runtime_checkable
class Driver(Protocol):
    def act(self, observation: Observation) -> Action: ...


Factory = Callable[[PolicyContext, dict[str, JsonValue]], Driver]


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(upper, max(lower, value))


def smoothstep(value: float) -> float:
    value = clamp(value)
    return value * value * (3.0 - 2.0 * value)


class BrakeDriver:
    def act(self, observation: Observation) -> Action:
        return Action(brake=1.0)


class RacingLineDriver:
    """The qualifying controller in Python; the frozen simulator supplies its speed plan."""

    def __init__(self, policy: Policy, plan: list[tuple[float, float, float]],
                 tuning: dict[str, float | list[float]], pace: float = 1.0) -> None:
        self.policy = policy
        self.plan = plan
        self.pace = pace
        self.tuning = {name: value for name, value in tuning.items() if isinstance(value, float)}
        scales = tuning["gearDriveScales"]
        if not isinstance(scales, list):
            raise TypeError("Missing gear drive scales")
        self.gears = scales

    def sample(self, station: float) -> tuple[float, float, float]:
        coordinate = station % self.policy.lap_length / self.policy.lap_length * len(self.plan)
        first = int(coordinate) % len(self.plan)
        blend = coordinate - math.floor(coordinate)
        a = self.plan[first]
        b = self.plan[(first + 1) % len(self.plan)]
        return (a[0] + (b[0] - a[0]) * blend,
                a[1] + (b[1] - a[1]) * blend,
                (a[2] + (b[2] - a[2]) * blend) * self.pace)

    def act(self, observation: Observation) -> Action:
        car = observation.ego
        config = self.policy.controller
        tuning = self.tuning
        speed = max(0.0, car.speed)
        lookahead = config.lookahead_metres + config.lookahead_seconds * speed
        tx, ty, _ = self.sample(car.station + lookahead + speed * config.prediction_seconds)
        dx = tx - car.x - car.vx * config.prediction_seconds
        dy = ty - car.y - car.vy * config.prediction_seconds
        error = math.atan2(dy, dx) - car.heading - car.yaw_rate * config.prediction_seconds
        curvature = 2.0 * math.sin(error) / max(1.0, math.hypot(dx, dy))
        normalized = clamp(speed * 17.0 / tuning["maxForwardSpeed"], 0.0, 1.5)
        fade = smoothstep((normalized - tuning["steerFadeStart"]) / (1.0 - tuning["steerFadeStart"]))
        maximum_steer = tuning["maxSteerLowSpeed"] + (
            tuning["maxSteerHighSpeed"] - tuning["maxSteerLowSpeed"]) * fade
        steer = clamp(math.atan(tuning["wheelbase"] / 17.0 * curvature) / maximum_steer, -1.0, 1.0)
        target_speed = self.sample(car.station + speed * 0.08)[2]
        acceleration = (target_speed - speed) * config.speed_gain
        throttle = clamp(acceleration / 5.0)
        brake = clamp(-acceleration / 20.0)
        if config.acceleration_feedforward > 0:
            before = self.sample(car.station - 5.0)[2]
            after = self.sample(car.station + 5.0)[2]
            planned = (after * after - before * before) / 20.0
            drag = tuning["rollingResistance"] / 17.0 + speed * speed * 17.0 * tuning["aerodynamicDrag"]
            force = planned + acceleration + drag
            rise = smoothstep((car.rpm - tuning["idleRpmNormalized"]) /
                              max(0.01, 0.72 - tuning["idleRpmNormalized"]))
            fall = smoothstep((car.rpm - 0.84) / 0.22)
            torque = (0.72 + 0.26 * rise) * (1.0 - 0.22 * fall)
            drive = tuning["engineAcceleration"] / 17.0 * torque * self.gears[max(0, min(7, car.gear - 1))]
            ratio = clamp(speed * 17.0 / tuning["maxForwardSpeed"] / tuning["brakeFullEffectSpeed"])
            braking = tuning["brakeDeceleration"] / 17.0 * (tuning["brakeLowSpeedScale"] + (
                1.0 - tuning["brakeLowSpeedScale"]) * smoothstep(ratio) ** tuning["brakeSpeedCurveExponent"])
            throttle += (clamp(force / max(0.1, drive)) - throttle) * config.acceleration_feedforward
            brake += (clamp(-force / max(0.1, braking)) - brake) * config.acceleration_feedforward
        terminal = tuning["maxForwardSpeed"] / 17.0 + 30.0 / 3.6
        if target_speed >= terminal - 0.1 and abs(steer) < 0.1 and self.sample(
                car.station + speed * 0.5)[2] >= terminal - 0.1:
            throttle, brake = 1.0, 0.0
        return Action(steer, clamp(throttle), clamp(brake))


class FollowingDriver(RacingLineDriver):
    def __init__(self, policy: Policy, plan: list[tuple[float, float, float]],
                 tuning: dict[str, float | list[float]], options: FollowingOptions) -> None:
        super().__init__(policy, plan, tuning, options.pace)
        self.headway = options.headway
        self.gap = options.gap_metres

    def act(self, observation: Observation) -> Action:
        action = super().act(observation)
        car = observation.ego
        throttle, brake = action.throttle, action.brake
        for opponent in observation.opponents:
            other = opponent.state
            distance = (other.station - car.station + car.lap_length / 2) % car.lap_length
            distance -= car.lap_length / 2
            if distance <= 0 or abs(other.lane - car.lane) > 3:
                continue
            clearance = distance - 83.6 / 17
            desired = self.gap + max(0.0, car.speed) * self.headway
            target = max(0.0, other.speed + (clearance - desired) * 0.8)
            difference = target - car.speed
            throttle = min(throttle, clamp(difference / 5))
            brake = max(brake, clamp(-difference / 15))
        return Action(action.steer, throttle, brake)


def create_driver(config: DriverConfig, context: PolicyContext, simulator: Simulator) -> Driver:
    if config.algorithm in ("racing_line", "follow_line"):
        options = RacingLineOptions.model_validate(config.parameters) if config.algorithm == "racing_line" else (
            FollowingOptions.model_validate(config.parameters))
        policy = load(config.line, simulator)
        simulator.normalize(serialize(policy))
        if isinstance(options, FollowingOptions):
            return FollowingDriver(policy, simulator.plan(), simulator.tuning(), options)
        return RacingLineDriver(policy, simulator.plan(), simulator.tuning(), options.pace)
    if config.algorithm == "brake":
        if config.parameters:
            raise ValueError("brake does not accept parameters")
        return BrakeDriver()
    if config.algorithm == "human":
        if config.parameters:
            raise ValueError("human does not accept parameters")
        return BrakeDriver()
    module_name, factory_name = config.algorithm.split(":")
    factory = cast(Factory, getattr(importlib.import_module(module_name), factory_name))
    driver = factory(context, dict(config.parameters))
    if not isinstance(driver, Driver):
        raise TypeError(f"{config.algorithm} must return an object with act(observation)")
    return driver
