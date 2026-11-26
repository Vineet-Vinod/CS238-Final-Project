"""Single-window Silverstone encounters with an earlier cue about a defender."""
import math
from dataclasses import dataclass

from racing.algorithms.recurrent_overtake import Features, TacticalDriver, TrackDriver
from racing.algorithms.recurrent_overtake.encounters import (
    DECISION_STEPS,
    GAMMA,
    Episode,
    Scenario,
    Selector,
    Transition,
    choose_tactic,
    encounter_config,
)
from racing.helpers.environment import DT, RaceEnvironment
from racing.helpers.racing_dataclasses import Action, Observation
from racing.helpers.simulator import Simulator

FOLLOW = (True, False, False, False)


@dataclass(frozen=True)
class Pattern:
    seed: int
    instance: int
    station: float
    gap: float
    pace: float
    side: int
    closes: bool
    cue_start: float
    cue_length: float
    cue_size: float
    decision: int
    close_delay: float

    @property
    def decision_seconds(self) -> float:
        return self.decision * DECISION_STEPS * DT

    @property
    def cue_decision(self) -> int:
        return round((self.cue_start + self.cue_length / 2) / (DECISION_STEPS * DT))


class PatternDefender(TrackDriver):
    def __init__(self, simulator: Simulator, pattern: Pattern) -> None:
        super().__init__(simulator, pattern.pace)
        self.pattern = pattern
        self.offset = 0.0

    def sample(self, station: float) -> tuple[float, float, float]:
        x, y, speed = super().sample(station)
        node = self.node(station)
        offset = min(node.left - node.offset - .4, max(-node.right - node.offset + .4, self.offset))
        return x - node.tangent_y * offset, y + node.tangent_x * offset, speed

    def act(self, observation: Observation) -> Action:
        p = self.pattern
        phase = (observation.time - p.cue_start) / p.cue_length
        direction = 1 if p.side == 2 else -1
        # The two types make opposite early moves, then return to their usual line.
        self.offset = (direction * (1 if p.closes else -1) * p.cue_size * math.sin(math.pi * phase) ** 2
                       if 0 < phase < 1 else 0.0)
        elapsed = observation.time - p.decision_seconds - p.close_delay
        if p.closes and 0 < elapsed < 4:
            cycle = min(1.0, elapsed / 1.25, (4 - elapsed) / 1.25)
            self.offset = direction * 2.6 * (3 - 2 * cycle) * cycle ** 2
            self.pace = p.pace + (.83 - p.pace) * cycle
        return super().act(observation)


def run_pattern(pattern: Pattern, selector: Selector) -> Episode:
    """Use forced following before one decision, then execute that choice to the outcome."""
    scenario = Scenario(pattern.seed, pattern.station, pattern.gap, pattern.pace, "hold",
                        seconds=pattern.decision_seconds + 14 - 8)
    with RaceEnvironment(encounter_config(scenario)) as env:
        attacker, defender = env.racers
        driver = TacticalDriver(attacker.simulator)
        driver.pace = pattern.pace
        attacker.driver = driver
        defender.driver = PatternDefender(defender.simulator, pattern)
        for racer, station in ((attacker, pattern.station), (defender, pattern.station + pattern.gap)):
            racer.state = racer.simulator.reset(station, driver.node(station).offset)

        encoder = Features()
        observation = env.observations()["attacker"]
        features = encoder.encode(observation, driver)
        transitions: list[Transition] = []
        for index in range(pattern.decision + 1):
            gate = index == pattern.decision
            if gate:
                driver.pace = driver.settings.pace
            mask = driver.decision_mask(observation) if gate else FOLLOW
            reset = encoder.reset
            chosen = choose_tactic(selector, features, mask, reset)
            if not mask[chosen]:
                raise ValueError("Pattern selector chose a masked tactic")
            action = driver.select(chosen, observation)
            start = env.steps
            gain_start = attacker.distance - defender.distance
            contact = off_track = passed = False
            while not env.done and env.steps < start + (14 * 120 if gate else DECISION_STEPS):
                observation = env.step()["attacker"]
                contact |= any(r.contacts > 0 or r.state.barrier_contact for r in env.racers)
                off_track |= any(not r.state.on_track or r.state.invalid for r in env.racers)
                separation = driver.separation(observation)
                passed |= (driver.pass_merged or
                           (separation is not None and separation <= -driver.settings.clearance))
                if driver.pass_merged or attacker.failure or defender.failure:
                    break
            failure = attacker.failure or defender.failure
            clean = driver.pass_merged and not failure and not contact and not off_track
            duration = (env.steps - start) / DECISION_STEPS
            # Charge an attempt at commitment. Award the outcome at its actual elapsed time.
            outcome = 10 * clean - 20 * (contact or off_track)
            reward = (GAMMA ** duration * outcome - 4 * (action >= 2)) if gate else 0.0
            terminal = gate or bool(failure) or env.done
            if index + 1 == pattern.decision:
                driver.pace = driver.settings.pace
            next_features = encoder.encode(observation, driver)
            next_mask = driver.decision_mask(observation) if index + 1 == pattern.decision else FOLLOW
            transitions.append(Transition(features, mask, action, reward, duration, next_features,
                                          next_mask, terminal, reset, encoder.reset))
            if terminal:
                return Episode(scenario, transitions, clean, passed, contact, off_track,
                               attacker.distance - defender.distance - gain_start, env.steps * DT,
                               env.steps, driver.abort_count, failure, driver.diagnostics)
            features = next_features
    raise RuntimeError("Pattern missing terminal transition")
