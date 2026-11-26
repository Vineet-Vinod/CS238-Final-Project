"""Checkpoint-backed factory for ordinary headless and live race sessions."""
from pathlib import Path

from pydantic import JsonValue

from racing.algorithms.recurrent_overtake import Features, TacticalDriver
from racing.algorithms.recurrent_overtake.encounters import (
    DECISION_STEPS,
    Resettable,
    Selector,
    baseline,
    choose_tactic,
)
from racing.helpers.environment import DT
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext
from racing.helpers.simulator import Simulator


class SelectedDriver(TacticalDriver):
    def __init__(self, simulator: Simulator, selector: Selector) -> None:
        super().__init__(simulator)
        self.selector = selector
        self.encoder = Features()
        self.next_decision = 0.0

    def act(self, observation: Observation) -> Action:
        epoch = self.target_epoch
        self.refresh_target(observation)
        if self.target_epoch != epoch:
            self.encoder.previous_lane = None
            if isinstance(self.selector, Resettable):
                self.selector.reset_memory()
        if observation.time + 1e-9 >= self.next_decision:
            encoded = self.encoder.encode(observation, self)
            mask = self.decision_mask(observation)
            self.select(choose_tactic(self.selector, encoded, mask, self.encoder.reset), observation)
            self.next_decision = observation.time + DECISION_STEPS * DT
        return super().act(observation)


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> SelectedDriver:
    checkpoint = parameters.get('checkpoint')
    policy = parameters.get('policy')
    selector: Selector
    if isinstance(checkpoint, str) and set(parameters) == {'checkpoint'}:
        from racing.algorithms.recurrent_overtake.learning import load_policy

        selector = load_policy(Path(checkpoint), context.seed)
    elif policy in ('follow', 'random', 'handcoded') and set(parameters) == {'policy'}:
        selector = baseline(str(policy), context.seed)
    else:
        raise ValueError('Provide exactly one checkpoint path or baseline policy parameter')
    with Simulator(context.data) as simulator:
        return SelectedDriver(simulator, selector)
