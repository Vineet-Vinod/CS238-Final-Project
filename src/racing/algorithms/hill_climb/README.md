# Hill-climbed line with traffic following

This is the complete sample algorithm. Three racers load the saved Silverstone
line and use the same controller, with a throttle/brake gap rule to follow each
other. The live view follows the rear car so you can see the cars ahead. The
default pace is 0.95. Contacts retire drivers.

From the repository root:

```sh
make race ARGS="--config src/racing/algorithms/hill_climb/race.json"
make race-live ARGS="--config src/racing/algorithms/hill_climb/race.json"
```

The CLI creates a fresh output directory for every run. Use `--laps`, `--seed`,
`--seconds` or `--output` to override the config. `human-race.json` adds a local
human; `qualifying.json` runs the original fast driver at full pace.

- `driver.py`: `make_driver` builds the following policy; `make_qualifying_driver`
  builds the original qualifying controller.
- `policy.py`: saved-line loading, initialization and mutations.
- `trainer.py`, `evaluation.py` and `cli.py`: training and three-lap qualifying evaluation.
- `options.py`: Pydantic validation for this algorithm's inputs.
- `hill_climb_dataclasses.py`: this algorithm's controller, node and policy types.
- `report.py` and `report.html`: qualifying reports.

Train or evaluate with the existing commands:

```sh
make train-ai ARGS="--seconds 60 --output build/racing/new-search"
make evaluate-ai ARGS="--report --output build/racing/new-evaluation"
```

For a new strategy, create a sibling directory under `racing/algorithms`.
Implement `act(observation: Observation) -> Action` and a factory accepting
`PolicyContext` and `dict[str, JsonValue]`. The factory may load weights, validate
parameters and initialize state. The context supplies the driver name, seed,
track geometry and simulator data directory. A fresh factory instance is created
on every environment reset.

Select the factory directly in a race config:

```json
{
  "racers": [
    {"name": "my-agent", "algorithm": "racing.algorithms.my_strategy.driver:make_driver"},
    {"name": "baseline", "algorithm": "racing.algorithms.hill_climb.driver:make_driver"}
  ],
  "laps": 3
}
```

Keep the strategy's policy, training code, input models, dataclasses and configs
in its directory. Put its tests in `src/tests/test_my_strategy.py`. Shared
interfaces and utilities are in `racing.helpers`; adding an algorithm does not
require editing the helper package or C++ bridge.
