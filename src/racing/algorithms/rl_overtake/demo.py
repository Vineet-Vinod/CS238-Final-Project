"""Launch existing regression scenarios with their tested tuning."""
import sys

from racing.algorithms import catch_up, overtake, rl_overtake
from racing.helpers.session import main

if __name__ == "__main__":
    scenarios = {"catch-up": catch_up.race_config, "overtake": overtake.race_config,
                 "attacker-follow": rl_overtake.race_config, "attacker-defender": rl_overtake.race_config}
    if len(sys.argv) < 2 or sys.argv[1] not in scenarios:
        raise SystemExit("Choose: " + ", ".join(scenarios))
    scenario = sys.argv.pop(1)
    config = scenarios[scenario]()
    if scenario == "attacker-defender":
        defender = config.racers[0].model_copy(update={"parameters": {"pace": 0.89, "strategy": "rl"}})
        config = config.model_copy(update={"racers": (defender, config.racers[1])})
    raise SystemExit(main(config))
