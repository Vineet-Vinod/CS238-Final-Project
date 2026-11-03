import importlib
from collections.abc import Callable
from typing import Protocol, cast, runtime_checkable

from pydantic import JsonValue

from racing.helpers.config import DriverConfig
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext


@runtime_checkable
class Driver(Protocol):
    def act(self, observation: Observation) -> Action: ...


@runtime_checkable
class TrajectoryDriver(Driver, Protocol):
    def sample(self, station: float) -> tuple[float, float, float]: ...


Factory = Callable[[PolicyContext, dict[str, JsonValue]], Driver]


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(upper, max(lower, value))


def smoothstep(value: float) -> float:
    value = clamp(value)
    return value * value * (3.0 - 2.0 * value)


class BrakeDriver:
    def act(self, observation: Observation) -> Action:
        return Action(brake=1.0)


def create_driver(config: DriverConfig, context: PolicyContext) -> Driver:
    if config.algorithm in ("brake", "human"):
        if config.parameters:
            raise ValueError(f"{config.algorithm} does not accept parameters")
        return BrakeDriver()
    aliases = {
        "racing_line": "racing.algorithms.hill_climb.driver:make_qualifying_driver",
        "follow_line": "racing.algorithms.hill_climb.driver:make_driver",
    }
    algorithm = aliases.get(config.algorithm, config.algorithm)
    module_name, factory_name = algorithm.split(":")
    parameters = dict(config.parameters)
    if config.line is not None:
        parameters.setdefault("line", str(config.line))
    factory = cast(Factory, getattr(importlib.import_module(module_name), factory_name))
    driver = factory(context, parameters)
    if not isinstance(driver, Driver):
        raise TypeError(f"{algorithm} must return an object with act(observation)")
    return driver
