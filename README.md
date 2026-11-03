# CS238 Silverstone driving baseline

A standalone Unreal project for the CS238 multi-agent racing work. Launch directly
onto Silverstone in the existing Ferrari and drive unlimited laps. The driving HUD
shows lap timing and validity, the circuit/pit minimap, speed, gear, RPM and applied
pedal bars. Human driving defaults to unlimited laps. Python sessions configure
finite races with AI and human drivers.

## Install and run

Install Git and **Unreal Engine 5.8.3 or a newer 5.8 patch**, plus the C++
toolchain for your operating system. Older Unreal versions cannot reliably read
these assets; the build scripts reject other major/minor versions.

All track and vehicle assets are included as native Unreal files. The engine is
installed separately. `FormulaForge.uproject` and the 
internal module name are retained to preserve Unreal asset paths.

Clone into a writable folder outside the engine installation:

```sh
git clone https://github.com/Vineet-Vinod/CS238-Final-Project.git
cd CS238-Final-Project
```

Allow 35 GiB for generated build output in addition to the engine installation.
First builds can take tens of minutes. Linux packaging and driving have been
tested; native Windows and macOS builds remain unverified.

### Linux

Download and extract [Epic's Linux installed engine](https://www.unrealengine.com/en-US/linux),
which requires an Epic account. Use its bundled build SDK and a Vulkan-capable
GPU/driver. The build helper also requires GNU Make, a C++20 compiler,
Bubblewrap and a working systemd user session.

On Ubuntu/Debian, install the command-line dependencies:

```sh
sudo apt update
sudo apt install git build-essential bubblewrap
```

From the cloned project folder, replace the example below with your extracted
engine's absolute path. `UE_ROOT` must contain `Engine/Build/Build.version`;
do not point it at the nested `Engine` folder.

```sh
export UE_ROOT="/absolute/path/to/UnrealEngine"
make package
make run
```

Use `make run ARGS=-windowed` for a window. Set `UE_ROOT` again in a new shell
before building. Linux commands cap each job at 4 GB RAM with no swap and stop
if total machine memory usage reaches 10 GB. Close other memory-heavy programs
if the guard refuses to start. The helper preserves at least 10 GiB free disk
space, limits project build/content storage to 35 GiB, and keeps Unreal writes
inside this project through a filesystem sandbox.

### Windows

Install Unreal through the [Epic Games Launcher](https://dev.epicgames.com/documentation/en-us/unreal-engine/install-unreal-engine)
and follow [Epic's Visual Studio setup guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/setting-up-visual-studio-development-environment-for-cplusplus-projects-in-unreal-engine)
for the C++ workloads, MSVC compiler and Windows SDK. Use a short checkout path
to avoid toolchain path-length limits.

Open PowerShell in the cloned project folder. Adjust `UE_ROOT` if you installed
Unreal elsewhere; it must name the folder containing `Engine`.

```powershell
$env:UE_ROOT = "C:\Program Files\Epic Games\UE_5.8"
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\unreal.ps1 package
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\unreal.ps1 run
```

The execution-policy override applies only to that PowerShell process. Add
`-GameArgs "-windowed"` to the run command to play in a window.

### macOS

Install Unreal through the [Epic Games Launcher](https://dev.epicgames.com/documentation/en-us/unreal-engine/install-unreal-engine)
and install full Xcode. Check [Epic's macOS requirements](https://dev.epicgames.com/documentation/en-us/unreal-engine/macos-development-requirements-for-unreal-engine)
for a compatible macOS/Xcode combination. Select Xcode and complete its setup:

```sh
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
sudo xcodebuild -runFirstLaunch
```

From the cloned project folder, set the engine path to your installation. This
example is the helper's default location:

```sh
export UE_ROOT="/Users/Shared/Epic Games/UE_5.8"
make package
make run
```

The Linux memory guard and filesystem sandbox do not apply to Windows or macOS.

### Subsequent launches and development

Build once, then use your platform's `run` command for subsequent launches.
Run `package` again after changing source or assets, including after pulling
updates. For editor development, use `make build` on Linux/macOS or
`powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\unreal.ps1 build`
on Windows, then open `FormulaForge.uproject` and press Play.

If a helper reports that the package is missing, run `package` first. Build
logs are under `build/unreal/logs/`; packaged output is under
`build/unreal/package/Linux/`, `Windows/` or `Mac/`.

## Python races and training

All new AI development lives in `src/racing`. Python owns policy decisions,
training, observations, race configuration, lap counts, contact rules and results.
`src/racing/helpers/bridge.cpp` is the single C++ translation file, with declarations in
`bridge.hpp`. It exposes the existing game physics to Python and sends live
states to Unreal. Vehicle handling and track assets remain unchanged.

Install Python 3.12 or newer and `uv`, plus the Linux build dependencies above.
`uv.lock` pins dependencies; all environment and dependency caches stay here.

```sh
make ai-build       # uv sync and build the small physics library
make python-check   # strict mypy, Ruff and pytest under src/tests
```

### Configure and run a race

The same Python policies and 120 Hz physics run in headless and live modes.
Headless runs need no Unreal installation. Live mode opens one Unreal process,
shows every car and the existing driving HUD, and returns keyboard/controller
inputs to Python. Python advances every car together; rendering cannot skip
physics steps. Live mode sends display/input frames at 30 Hz.

```sh
# Two drivers following the saved line, with simple traffic spacing.
make race ARGS="--racers 2 --laps 3 --output build/racing/two-cars"

# Watch the saved 1:21.503 qualifying driver. Build the updated game first.
make package
make run-ai

# Watch a configured race, or drive against two Python agents.
make race-live ARGS="--config src/racing/algorithms/hill_climb/race.json --output build/racing/watch-01"
make race-live ARGS="--config src/racing/algorithms/hill_climb/human-race.json"
```

`make run-ai` runs a single Python qualifying driver for three laps. It accepts
the same arguments as `make race-live`, such as `--laps`, `--config` and `--output`.
`make run` still starts the original unlimited human time trial. Run `make package`
after changing the bridge or Unreal integration. Python-only changes require no
Unreal rebuild.

Default CLI runs create a new directory under `build/racing/sessions`.
Use a fresh output directory when specifying one yourself. It contains the validated `config.json`,
`results.json`, streamed per-driver telemetry CSVs and memory statistics. Live runs
also save Unreal logs. Ctrl+C, closing the game, finishing every racer or reaching
`seconds` ends the session. `seconds` limits simulated time, excluding pauses.
The process exits with status 2 if any driver fails to finish valid laps.

A racer entry configures one car. The array length is the number of racers,
bounded at 16 to keep memory use predictable. For example:

```json
{
  "mode": "live",
  "laps": 3,
  "seconds": 900,
  "seed": 42,
  "collisions": "dnf",
  "output": "build/racing/my-race",
  "racers": [
    {"name": "human", "algorithm": "human"},
    {"name": "baseline", "algorithm": "follow_line"},
    {"name": "slower", "algorithm": "follow_line", "parameters": {"pace": 0.9}}
  ]
}
```

Available algorithms:

| Algorithm | Behavior |
| --- | --- |
| `racing_line` | Python qualifying controller using the saved line; ignores opponents |
| `follow_line` | Same controller with a simple throttle/brake gap rule for traffic |
| `human` | One local human, live mode only; camera/HUD follow this racer |
| `brake` | Holds the brakes, useful for experiments |
| `module:factory` | Loads your Python policy factory |

`line` selects a different `.ffline` for `racing_line` or `follow_line`. `pace` is between 0 and 1.
`follow_line` defaults to 0.95 pace for traffic margin and also accepts
`headway` in seconds and `gap_metres`. The gap rule
follows cars; it does not plan overtakes. `--racers N` replaces the configuration's
racer list with N `follow_line` drivers.

Cars start from rest in a single-file grid, seven metres apart. The first car
starts its timed outlap immediately; cars behind it begin timing as they cross
the start line. Each car must then complete the requested number of full laps.
Native timing gates and track limits determine validity. Set `fail_on_invalid`
to true for qualifying evaluation, which retires a car immediately after a
violation. Otherwise a racer can recover and complete subsequent laps.

The frozen simulator has no car-to-car impulse model. `collisions: "dnf"` detects
oriented vehicle-body overlaps at every physics step and retires both drivers.
`"ghost"` allows overlap for independent comparisons. Retired and finished cars
no longer participate in contact checks. Both rules run identically headless
and live. They leave the existing vehicle and barrier physics intact.

In live sessions, pause, camera and gearbox controls remain available. Reset is
disabled during Python races; start another session to reset the whole grid.
The existing HUD follows the human, or the racer named by `follow`, or the first
racer. It adds a race label and opponent minimap markers. The energy indicator
remains static presentation, not an ERS model.

### Write and evaluate Python policies

Implement `act(observation) -> Action` and expose a factory that accepts
`PolicyContext` and a dictionary of parameters. For a working example, see
`src/racing/algorithms/preview/driver.py`, selectable as
`racing.algorithms.preview.driver:make_preview_driver`. The complete racing
example is in `src/racing/algorithms/hill_climb`, including its driver, training,
input models and race configs.
Validate your algorithm's configuration with Pydantic as that example does.
Keep each algorithm in its own directory under `racing/algorithms`, with its
local dataclasses in `<algorithm>_dataclasses.py`. Shared observation/action types
are in `racing.helpers.racing_dataclasses`.

Observations are immutable dataclasses containing the ego car, opponents within
`opponent_range` metres, five track-preview points and simulation time. Distances
are metres, speeds metres per second, and angles radians. Steering is bounded
at [-1, 1]; throttle and brake at [0, 1]. Actions can request automatic gears or
individual shifts. Policies cannot change the physics tuning through this API.

Every policy receives the same pre-step state. Opponents outside the configured
range are absent; this is a starting observation interface, without sensor noise
or occlusion. The context supplies a per-driver seed, the track geometry and the simulator
data directory.
Use your own seeded RNG for reproducible stochastic policies.

```python
from racing.helpers.config import RaceConfig
from racing.helpers.environment import RaceEnvironment
from racing.helpers.racing_dataclasses import Action

with RaceEnvironment(RaceConfig(seconds=2)) as race:
    observations = race.observations()
    while not race.done:
        # Omit actions to use configured policies, or supply actions by racer name.
        observations = race.step({"baseline": Action(throttle=0.2)})
    result = race.result()
    observations = race.reset()
```

Use `Simulator.reset()`, `state()` and `step(Action(...))` for a single car.
Use `RaceEnvironment` for joint observations, policy evaluation and episode
termination. `run_session(config)` adds output files and live presentation.
Run your own headless experiments through
`bash tools/unreal.sh native uv run python -m racing.algorithms.my_strategy.train` to retain the
resource limits. Use `bash tools/unreal.sh race uv run python -m racing.algorithms.my_strategy.train`
when your Python script calls `run_session()` in live mode.
`Simulator.reference_evaluate()` retains the original native qualifying stint
for regression comparisons; normal evaluation and training use the Python driver.

### Hill climbing

The included `Content/AI/silverstone.ffline` is the original 1:21.503 qualifying
policy. Python implements line initialization orchestration, mutations, hill
climbing, evaluation, checkpoints, CLI and reports. The bridge retains access
to the simulator's existing minimum-curvature and speed-profile geometry helpers.
There is no genetic algorithm.

```sh
# Initialize from track geometry and train without a human lap.
make train-ai ARGS="--seconds 3600 --seed 42 --output build/racing/search-01"

# Refine the saved fast policy.
make train-ai ARGS="--line Content/AI/silverstone.ffline --mutation-scale 0.1 --seconds 3600 --output build/racing/refinement-01"

# Evaluate an outlap, pushlap and inlap; only the pushlap scores.
make evaluate-ai ARGS="--report --output build/racing/verification-01"
```

`initial.ffline`, `best.ffline`, `best.json`, `run.json` and `history.csv` retain
the policy, score and search history. Reports add `telemetry.csv` and an
interactive `report.html`. `--evaluations N` and `--seconds N` bound the search
at candidate boundaries. Best checkpoints are written atomically.

A policy file is specific to this track and physics. Seeded runs reproduce
results with the same interpreter, library and data. Python's floating-point
controller can differ slightly from the original C++ controller; the baseline
regression checks valid laps and agreement within 0.01 seconds.

Linux native compilation, training, headless races and checks run under a 1.5 GB
job cap with no swap. Live Python and Unreal share one guarded job capped at
4 GB. The existing guard also stops at 10 GB total machine usage, preserves free
disk space, serializes heavy jobs and makes paths outside this repo read-only.
The Python bridge and live transport are currently supported on Linux.

## Controls

| Action | Keyboard | Controller |
| --- | --- | --- |
| Throttle | W | Right trigger |
| Brake / reverse | S or Space | Left trigger or B / Circle |
| Steer | A / D | Left stick |
| Shift down / up | Q / E | Left / right shoulder |
| Toggle automatic shifting | M | X / Square |
| Cockpit / chase camera | C | View / Select |
| Reset to start | R | Y / Triangle |
| Pause / resume | P | Menu / Start |
| Quit | Escape | Close the application |

Manual shifting and cockpit view are the defaults, matching Formula Forge.
Crossing the start line starts timing; subsequent full laps continue indefinitely.
Leaving the track or hitting a barrier invalidates the lap without ending driving.
Reset clears this run's lap timing. There is no persistent best-lap save.

## Code layout

```text
src/
├── racing/
│   ├── helpers/                 # Bridge, simulator API, runner, config and shared types
│   └── algorithms/
│       ├── hill_climb/           # Saved-line drivers, training, reports and race configs
│       └── preview/              # Minimal policy factory example
└── tests/
    ├── test_racing.py            # Shared simulator/runner checks
    └── test_hill_climb.py        # Qualifying parity and three-car following example
```

Start with [the hill-climb example](src/racing/algorithms/hill_climb/README.md).
Its `race.json` runs three hill-climbed racers following each other. Both headless
and live execution use the same factory entrypoint:

```sh
make race ARGS="--config src/racing/algorithms/hill_climb/race.json"
make race-live ARGS="--config src/racing/algorithms/hill_climb/race.json"
```

Create another directory under `racing/algorithms` for your next policy. Keep its
policy, belief state, trajectories, training, input models and configs together.
Select it with `racing.algorithms.<name>.driver:make_driver` in a racer config;
no helper-package edits or C++ changes are required. The `racing_line` and
`follow_line` short names remain available for the existing baseline.

`Source/FormulaForge` contains the existing vehicle/track simulator and Unreal
view. `FFGame.cpp` includes the bridge from `src/racing/helpers` for Python-session
display/input. Normal human driving still follows the existing game loop.
`Content/Generated/Data` contains surfaces, barriers, white lines and manifests.

## Checks and output

```sh
make input-check  # Linux packaged keyboard/controller test, then exit
```

After packaging, the Linux input test checks acceleration, both steering
directions, braking, reset, gearbox/camera toggles and pause/resume through
Unreal's input system. It injects input events; a physical controller is not
required.

Builds, packages, shader caches, logs and saves are ignored by Git under `build/`,
`Binaries/`, `Intermediate/` and `Saved/`. The Linux executable is
`build/unreal/package/Linux/FormulaForge/Binaries/Linux/FormulaForge`.
Runtime logs are in `build/unreal/logs/game.log`.
