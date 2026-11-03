# CS238 Silverstone driving baseline

A standalone Unreal project for the CS238 multi-agent racing work. Launch directly
onto Silverstone in the existing Ferrari and drive unlimited laps. The driving HUD
shows lap timing and validity, the circuit/pit minimap, speed, gear, RPM and applied
pedal bars. There are no map/car selectors, menus, results
screens or finite sessions.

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

## AI qualifying driver

After `make package`, watch the saved Silverstone driver with the full driving HUD:

```sh
make run-ai
make run-ai ARGS="-windowed"
```

The AI uses normal steering, throttle, brake and automatic gears at 120 physics
steps per second. It starts at rest just beyond the line, drives a full outlap,
and then continues flying laps indefinitely. Pause, reset and camera controls
remain available. `make run` still starts human driving with manual gears.
The HUD's energy/deployment indicator is static presentation, not an ERS model.

The included `Content/AI/silverstone.ffline` is the original 1:21.503 qualifying
policy. Its original training provenance is beside it. The port does not change
vehicle physics, handling, shifting, camera or circuit assets.

### Python hill climbing on Linux

The trainer lives in `src/racing`. Python implements initialization, mutations,
hill climbing, checkpoints, the CLI and reports. A small `ctypes` binding calls
our existing C++ simulation, controller and geometry planner. Vehicle physics
are shared with Unreal, with no second physics implementation in Python.

Install Python 3.12 or newer and `uv`, a C++20 compiler, GNU Make, Bubblewrap and
a systemd user session. No Unreal installation is needed for training. The
simulator data is included in `Content/Generated/Data`; no human lap is required.
`uv.lock` pins dependencies. `make python-setup` creates `.venv` and installs
those locked dependencies, including this project as an editable Python package.
After setup, `uv run racing-ai --help` lists the CLI options. Use the guarded Make
commands below for training and evaluation on this machine. They build the
physics binding automatically. All dependency caches and downloads stay here.

```sh
# Generate a line from track geometry and improve it for an hour.
make train-ai ARGS="--seconds 3600 --seed 42 --output build/racing/search-01"

# Continue from the included fast policy with smaller mutations.
make train-ai ARGS="--line Content/AI/silverstone.ffline --mutation-scale 0.1 --seconds 3600 --output build/racing/refinement-01"

# Evaluate the saved baseline and create an interactive telemetry report.
make evaluate-ai ARGS="--report --output build/racing/verification-01"

# Watch a trained policy in Unreal; quote this entire argument if its path has spaces.
make run-ai ARGS="-windowed -FFRacingLine=build/racing/search-01/best.ffline"
```

Each evaluation starts from rest and requires a clean outlap, pushlap and inlap.
Only the pushlap time scores. Track-limit violations, barrier contact, missed
timing gates and pit speeding reject the candidate. Hill climbing randomly
changes smooth sections of the line or speed profile, or controller settings,
and retains strict improvements. There is no genetic algorithm in this port.

Use a fresh output directory for every run. `initial.ffline`, `best.ffline`,
`best.json`, `run.json` and `history.csv` retain the policy, score and search
history. Evaluation with `--report` also saves `telemetry.csv` and `report.html`.
`--evaluations N` bounds the candidate count; `--seconds N` bounds the search
at candidate boundaries. Best checkpoints are written atomically. A policy file
is specific to this track and physics. Seeds reproduce Python runs with the same
interpreter, native library and data; they do not replay the old C++ RNG sequence.

`make python-check` runs strict mypy and Ruff through taskipy and uv. No tests
folder is required.

Python training and native compilation run one job at a time, capped at 1.5 GB RAM
and one CPU with job swap disabled. The Linux guard also monitors whole-machine
memory and free disk space. All outputs stay in this repo. Training on Windows
and macOS has not been verified; their packaged game accepts `-FFAI` as a game
argument and uses the staged default policy.

For a deterministic packaged-game check that exits after the three-lap stint:

```sh
make run-ai ARGS="-FFRacingLiveAudit -nullrhi -UseFixedTimeStep -FPS=30"
```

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

## Code for the AI work

- `Source/FormulaForge/FFSimulation.hpp` is the renderer-independent vehicle and
  circuit simulation. `Step(control, seconds)` advances one car; `Reset()` puts
  it near the start. `vehicle`, `trial`, `Project()` and `Sample()` expose state
  and track geometry. Load the surface/limits/pit data before driving, as shown
  in `AFormulaTrialPawn::BeginPlay()` in `Source/FormulaForge/FFGame.cpp`.
- `Source/FormulaForge/Native/arcade_vehicle.hpp` declares `ArcadeVehicleControl`, vehicle state and
  tuning. Simulation positions and velocities use 17 units per metre; station,
  lap length and `halfWidth` use metres. Unreal world coordinates in centimetres
  are `(simulation.y, -simulation.x, simulation.elevation) * 100 / 17`.
- `src/racing/trainer.py` implements hill climbing; `policy.py` implements the
  initialization and mutation choices. `racing_dataclasses.py` holds the policy
  types, and `options.py` validates CLI inputs and simulator results with Pydantic.
- `src/racing/native/physics.cpp` exposes the existing simulation through a
  shared library. It contains no search loop or candidate selection.
- `FFGame.cpp` polls human controls, runs the fixed-step accumulator and places
  the car/camera. This is the input integration point for future policies.
- `FFPresentation.cpp` streams the existing track tiles and sets lighting.
  `Content/Generated/Data` holds the surface triangles, barriers, white-line
  limits and manifests used by the native simulation and presentation.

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
