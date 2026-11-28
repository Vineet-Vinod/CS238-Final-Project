import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import torch

from racing.algorithms.recurrent_overtake import TACTICS
from racing.helpers.config import ROOT, RaceConfig
from racing.helpers.environment import DT, RaceEnvironment, car_contact


class RaceSelector:
    def __init__(self, policy, clear_memory):
        self.policy = policy
        self.clear_memory = clear_memory
        self.choice_cases = 0
        self.choices_changed = 0
        self.pass_or_wait_cases = 0
        self.pass_or_wait_changed = 0

    def reset_memory(self):
        self.policy.reset_memory()

    def __call__(self, observation, mask):
        if self.clear_memory:
            self.policy.reset_memory()
        action = self.policy(observation, mask)
        if not self.clear_memory and sum(mask) > 1:
            with torch.no_grad():
                values, _ = self.policy.network(torch.tensor([[observation]], dtype=torch.float32), None)
            zero_values = values[0, 0].tolist()
            zero_action = max((i for i, allowed in enumerate(mask) if allowed), key=zero_values.__getitem__)
            self.choice_cases += 1
            self.choices_changed += action != zero_action
            if any(mask[:2]) and any(mask[2:]):
                self.pass_or_wait_cases += 1
                self.pass_or_wait_changed += (action >= 2) != (zero_action >= 2)
        return action


def run(output, clear_memory):
    source = ROOT / "experiments/003-defender-decision-weight/live-five-drqn.json"
    settings = json.loads(source.read_text())
    settings.update(
        mode="headless",
        start_paused=False,
        automatic_gears=False,
        follow=None,
        output=str(output),
        racers=[racer for racer in settings["racers"] if racer["algorithm"] != "human"],
    )
    config = RaceConfig.model_validate(settings)
    output.mkdir()
    (output / "config.json").write_text(config.model_dump_json(indent=2) + "\n")

    with RaceEnvironment(config) as race, (output / "positions.csv").open("w", newline="") as file:
        drivers = [racer.driver for racer in race.racers]
        selectors = [RaceSelector(driver.selector, clear_memory) for driver in drivers]
        assert len(drivers) == len({id(selector.policy) for selector in selectors}) == 5
        for driver, selector in zip(drivers, selectors, strict=True):
            assert not selector.policy.network.training and selector.policy.epsilon == 0
            assert selector.policy.training["config"]["seed"] == 825
            driver.selector = selector

        car0 = race.racers[0].state
        starts = {r.name: (r.state.station - car0.station + car0.lap_length / 2) % car0.lap_length
                  - car0.lap_length / 2 for r in race.racers}
        assert all(r.state.on_track for r in race.racers)
        assert not any(car_contact(a.state, b.state) for a, b in combinations(race.racers, 2))
        writer = csv.writer(file)
        writer.writerow(("time_s", "car", "progress_m", "station_m", "lane_m", "speed_kph",
                         "laps", "finished", "failure", "on_track", "barrier_contact", "lap_invalid"))

        def snapshot():
            for r in race.racers:
                s = r.state
                writer.writerow((f"{race.steps * DT:.6f}", r.name, f"{starts[r.name] + r.distance:.5f}",
                                 f"{s.station:.5f}", f"{s.lane:.5f}", f"{s.speed * 3.6:.3f}", len(r.laps),
                                 int(r.finished), r.failure, int(s.on_track), int(s.barrier_contact), int(s.invalid)))

        snapshot()
        while not race.done:
            race.step()
            if race.steps % 12 == 0 or race.done:
                snapshot()
            if race.steps % 12000 == 0:
                print(f"{output.name}: {race.steps * DT:.0f}s simulated", flush=True)
        result = race.result()
        (output / "results.json").write_text(result.model_dump_json(indent=2) + "\n")
        checkpoint = ROOT / config.racers[0].parameters["checkpoint"]
        diagnostics = {
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "policy_mode": "reset_before_each_decision" if clear_memory else "intact",
            "cars": {
                r.name: {
                    "tactic_choices": dict(zip(TACTICS, selector.policy.counts, strict=True)),
                    "multi_action_cases": selector.choice_cases,
                    "multi_action_changes": selector.choices_changed,
                    "pass_or_wait_cases": selector.pass_or_wait_cases,
                    "pass_or_wait_changes": selector.pass_or_wait_changed,
                    "controller": driver.diagnostics,
                }
                for r, selector, driver in zip(race.racers, selectors, drivers, strict=True)
            },
        }
        (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
        print(output, result.reason, f"{result.simulated_seconds:.1f}s", flush=True)
        for car in result.racers:
            print(car.name, f"{len(car.laps)} laps", f"{car.elapsed_seconds:.2f}s",
                  car.failure or "finished", f"contacts={car.contact_count}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reset-memory", action="store_true")
    args = parser.parse_args()
    run(args.output, args.reset_memory)
