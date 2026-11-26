"""Deterministic scenarios and episode-bounded tactical transition collection."""
import argparse
import json
import math
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from racing.algorithms.recurrent_overtake import (
    Defender,
    Features,
    TacticalDriver,
)
from racing.algorithms.recurrent_overtake.opponents import ScriptedDefender, WarmupDriver
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import DT, RaceEnvironment

DECISION_STEPS = 60
GAMMA = 0.99
Selector = Callable[[list[float], tuple[bool, bool, bool, bool]], int]


@runtime_checkable
class Resettable(Protocol):
    def reset_memory(self) -> None: ...


def choose_tactic(selector: Selector, features: list[float], mask: tuple[bool, bool, bool, bool],
                  reset: bool) -> int:
    if reset and isinstance(selector, Resettable):
        selector.reset_memory()
    return selector(features, mask)


@dataclass(frozen=True)
class Scenario:
    seed: int
    station: float
    gap: float
    pace: float
    defender: Defender
    seconds: float = 65.0

    def __post_init__(self) -> None:
        if self.defender not in ('hold', 'protect_left', 'protect_right', 'reactive'):
            raise ValueError('Unknown defender type')
        if not all(math.isfinite(v) for v in (self.station, self.gap, self.pace, self.seconds)):
            raise ValueError('Scenario values must be finite')
        if self.station < 0 or not 10 <= self.gap <= 150 or not 0.3 <= self.pace <= 1:
            raise ValueError('Invalid scenario station, gap or pace')
        if not 0 < self.seconds <= 900 or not 0 <= self.seed < 2 ** 32:
            raise ValueError('Invalid scenario time budget or seed')


@dataclass(frozen=True)
class Transition:
    observation: list[float]
    mask: tuple[bool, bool, bool, bool]
    action: int
    reward: float
    duration: float
    next_observation: list[float]
    next_mask: tuple[bool, bool, bool, bool]
    terminal: bool
    reset: bool = False
    next_reset: bool = False


@dataclass
class Episode:
    scenario: Scenario
    transitions: list[Transition]
    clean_pass: bool
    any_pass: bool
    contact: bool
    off_track: bool
    relative_gain: float
    seconds: float
    steps: int
    aborts: int
    failure: str
    diagnostics: dict[str, int] = field(default_factory=dict)


def manifest(seed: int = 238, count: int = 24) -> dict[str, list[Scenario]]:
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    result: dict[str, list[Scenario]] = {"train": [], "evaluation": []}
    kinds: tuple[Defender, ...] = ("hold", "protect_left", "protect_right", "reactive")
    # Disjoint track sectors and unique seeds, fixed before training/tuning.
    for split, stations in (("train", (100, 900, 1900, 3000)),
                            ("evaluation", (500, 1400, 2400, 4000))):
        types = [kinds[i % (3 if split == "train" else 4)] for i in range(count)]
        rng.shuffle(types)
        for i in range(count):
            result[split].append(Scenario(seed * 10000 + (0 if split == "train" else 5000) + i,
                                         stations[i % len(stations)] + rng.uniform(-40, 40),
                                         rng.uniform(22, 35), rng.uniform(0.68, 0.76),
                                         types[i]))
    return result


def baseline(name: str, seed: int) -> Selector:
    rng = random.Random(seed)

    def select(features: list[float], mask: tuple[bool, bool, bool, bool]) -> int:
        if name == "random":
            return rng.choice([i for i, allowed in enumerate(mask) if allowed])
        if name == "handcoded":
            if features[0] and 0 < features[1] < 0.7:
                for i in (2, 3):
                    if mask[i]:
                        return i
            return 0
        return {"follow": 0, "prepare": 1, "pass_left": 2, "pass_right": 3}[name]

    return select


def encounter_config(scenario: Scenario) -> RaceConfig:
    return RaceConfig(racers=(DriverConfig(name="attacker", algorithm="brake"),
                              DriverConfig(name="defender", algorithm="brake")),
                      seconds=scenario.seconds + 8.0 + DT, laps=100, seed=scenario.seed,
                      fail_on_invalid=True, telemetry=False)


def warm_up(env: RaceEnvironment, scenario: Scenario) -> WarmupDriver:
    attacker, defender = env.racers
    driver = WarmupDriver(attacker.simulator, scenario.pace)
    attacker.driver = driver
    defender.driver = ScriptedDefender(defender.simulator, scenario.defender, scenario.pace)
    for racer, station in ((attacker, scenario.station), (defender, scenario.station + scenario.gap)):
        racer.state = racer.simulator.reset(station, driver.node(station).offset)
    for _ in range(8 * 120):
        env.step()
        if attacker.failure or defender.failure:
            break
    return driver


def run_encounter(scenario: Scenario, selector: Selector) -> Episode:
    config = encounter_config(scenario)
    with RaceEnvironment(config) as env:
        attacker, defender = env.racers
        warm_up(env, scenario)
        if attacker.failure or defender.failure:
            return Episode(scenario, [], False, False, any(r.contacts for r in env.racers),
                           any(not r.state.on_track for r in env.racers),
                           attacker.distance - defender.distance, env.steps * DT, env.steps,
                           0, "warmup:" + (attacker.failure or defender.failure))
        driver = TacticalDriver(attacker.simulator)
        attacker.driver = driver
        encoder = Features()
        observation = env.observations()["attacker"]
        features = encoder.encode(observation, driver)
        transitions: list[Transition] = []
        origin = attacker.distance - defender.distance
        contact = off_track = passed = False
        start = env.steps
        failure = ""
        while not env.done:
            mask = driver.decision_mask(observation)
            reset = encoder.reset
            chosen = driver.select(choose_tactic(selector, features, mask, reset), observation)
            previous = attacker.distance - defender.distance
            reward = 0.0
            steps = 0
            terminal = False
            for _ in range(DECISION_STEPS):
                observation = env.step()["attacker"]
                current = attacker.distance - defender.distance
                reward += GAMMA ** (steps / DECISION_STEPS) * (0.1 * (current - previous) - 0.02 * DT)
                previous = current
                steps += 1
                contact |= any(r.contacts > 0 or r.state.barrier_contact for r in env.racers)
                off_track |= any(not r.state.on_track or r.state.invalid for r in env.racers)
                lead = attacker.distance - defender.distance - scenario.gap
                passed |= lead >= driver.settings.clearance
                failure = attacker.failure or defender.failure
                # Continue until the merge completes; a momentary lead is not a clean pass.
                terminal = bool(failure) or env.done or driver.pass_merged
                if terminal:
                    break
            clean = driver.pass_merged and not contact and not off_track and not failure
            if terminal:
                reward += GAMMA ** ((steps - 1) / DECISION_STEPS) * (
                    10.0 * clean - 20.0 * (contact or off_track))
            following = encoder.encode(observation, driver)
            transitions.append(Transition(features, mask, chosen, reward, steps / DECISION_STEPS,
                                          following, driver.decision_mask(observation), terminal, reset, encoder.reset))
            features = following
            if terminal:
                break
        return Episode(scenario, transitions, clean,
                       passed, contact, off_track, attacker.distance - defender.distance - origin,
                       (env.steps - start) * DT, env.steps, driver.abort_count, failure, driver.diagnostics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("follow", "prepare", "pass_left", "pass_right", "random", "handcoded"),
                        default="handcoded")
    parser.add_argument("--station", type=float, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "Build/racing/recurrent_overtake/feasibility.json")
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "Build")
    episode = run_encounter(Scenario(238, args.station, 30, 0.7, "hold"), baseline(args.policy, 238))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(asdict(episode), indent=2) + "\n")
    print({key: value for key, value in asdict(episode).items() if key != "transitions"})


if __name__ == "__main__":
    main()
