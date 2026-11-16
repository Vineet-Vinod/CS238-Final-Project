# CS238 racing

Silverstone racing with Python policies and the existing Unreal simulator.
The saved qualifying driver runs a valid **1:21.503** pushlap.

## Layout

- `.venv/`: the single uv-managed Python environment.
- `Binaries/`: compiled Unreal/native code and the packaged game.
- `Build/`: objects, caches, logs, recordings, race results, Intermediate and Saved.
- `Config/`: Unreal project settings.
- `Content/`: track, vehicle, material and texture assets; `Data/` contains runtime
  data and the saved racing line.
- `Source/`: Unreal presentation, inputs and the shared vehicle/track simulation.
- `src/racing/helpers/`: simulator bridge, runner, types and reusable training/tracking code.
- `src/racing/algorithms/hill_climb/__init__.py`: the complete following-driver example.
- `src/tests/`: local checks.
- `tools/`: Unreal build/launch helpers and resource guards.

All generated output stays under `Build` or `Binaries`. On Linux the build helper
maps Unreal's fixed Intermediate/Saved/cache paths into `Build` inside its mount
namespace. There are no duplicate root folders or root symlinks.

## Run

Install Python 3.12+, uv, GNU Make, a C++20 compiler, Bubblewrap and Unreal Engine
5.8.3 or a newer 5.8 patch. Keep Unreal installed separately.

```sh
export UE_ROOT="/absolute/path/to/UnrealEngine"
make package
make run         # Human time trial, unlimited laps
make run-ai      # Three saved-line racers, three laps, live HUD
```

The AI example validates its parameters, loads the saved line, follows opponents
with a simple gap rule and builds a race config. It defaults to 0.95 pace and
shows the rear car so the others are visible ahead. No overtaking is planned.

```sh
make race ARGS="--racers 3 --laps 3"        # Same example, headless
make race-live ARGS="--racers 4 --laps 5"   # Same policies and physics, live
make python-check                        # mypy, Ruff and pytest
```

Headless runs require no Unreal installation. `make ai-build` creates `.venv`
with `uv sync --frozen` and builds the small physics library. Race runs create a
fresh directory under `Build/racing/sessions`, containing config, results and
per-car telemetry. Use `--output` to choose a fresh directory under `Build`.

## Your algorithm

Create a directory under `src/racing/algorithms` with a single `__init__.py` like
`hill_climb`. Implement `act(observation) -> Action` and a factory
`make_driver(context, parameters)`. Keep your strategy's state and behavior there;
use the shared helpers for simulation and execution. Add files only when needed.

Observations contain your car, nearby active opponents, five preview points and
simulation time. Positions are metres, speeds metres per second and angles
radians. Steering is [-1, 1]; throttle and brake are [0, 1]. Policies run at 120 Hz.
The context supplies the name, seed, circuit geometry and data directory.

The sample's `race_config()` shows how to spawn several drivers. Select any
factory with `DriverConfig(algorithm="racing.algorithms.my_policy:make_driver")`.
Use `RaceEnvironment` for reset/step/observe loops and `run_session(config)` for
telemetry and live presentation. A race may include one `human` driver in live
mode. Native timing gates and track limits determine lap validity. Car contact
retires drivers by default; `collisions="ghost"` permits overlap.

## Train the line

```sh
make train-ai ARGS="--seconds 3600 --output Build/racing/search"
make evaluate-ai ARGS="--report --output Build/racing/evaluation"
```

Training starts from track geometry, mutates the line/speed/controller settings
and retains strict improvements. Every evaluation requires a clean outlap,
pushlap and inlap; only the pushlap scores. The reusable trainer and reports are
in `helpers`. Checkpoints are atomic. There is no genetic algorithm.

## Controls and limits

W/S or triggers accelerate/brake; A/D or the left stick steer. E/Q or shoulders
shift; M toggles automatic gears; C changes camera; P pauses; Escape quits.
R resets human time trials. Python races reset through the Python API.

Linux commands serialize heavy jobs, cap native work at 1.5 GB and live/Unreal
work at 4 GB with swap disabled, and stop at 10 GB total machine usage. They keep
writes inside this repository and preserve 10 GiB free disk. Use the guarded Make
commands for experiments. The installed engine is never modified.

## Discrete trajectory experiment

`make discrete-race` runs the 100-line belief-based planner in the existing
simulator. `make discrete-live` uses the normal Unreal bridge, and
`make discrete-sweep` compares trajectory counts and inference cost. See the
[algorithm and evaluation notes](src/racing/algorithms/discrete_trajectories/README.md).
Simulator source and assets stay unchanged.
