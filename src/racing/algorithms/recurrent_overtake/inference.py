"""Checkpoint-backed factory for ordinary headless and live race sessions."""
from pathlib import Path

from pydantic import JsonValue

from racing.algorithms.recurrent_overtake import Features, TacticalDriver
from racing.algorithms.recurrent_overtake.encounters import DECISION_STEPS
from racing.algorithms.recurrent_overtake.learning import load_policy
from racing.helpers.environment import DT
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext
from racing.helpers.simulator import Simulator


class LearnedDriver(TacticalDriver):
    def __init__(self, simulator: Simulator, checkpoint: Path, seed: int) -> None:
        super().__init__(simulator)
        self.selector = load_policy(checkpoint, seed)
        self.encoder = Features()
        self.next_decision = 0.0

    def act(self, observation: Observation) -> Action:
        if observation.time + 1e-9 >= self.next_decision:
            encoded = self.encoder.encode(observation, self)
            self.select(self.selector(encoded, self.decision_mask(observation)), observation)
            self.next_decision = observation.time + DECISION_STEPS * DT
        return super().act(observation)


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> LearnedDriver:
    checkpoint = parameters.get('checkpoint')
    if not isinstance(checkpoint, str) or set(parameters) != {'checkpoint'}:
        raise ValueError('Provide exactly one checkpoint path parameter')
    with Simulator(context.data) as simulator:
        return LearnedDriver(simulator, Path(checkpoint), context.seed)
