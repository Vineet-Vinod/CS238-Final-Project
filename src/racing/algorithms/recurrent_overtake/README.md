# Independent recurrent overtaking pilot

An independent tactical DQN/DRQN experiment using only shared `racing.helpers` utilities.
The current controller tracks one opponent and guards passing and merging against surrounding traffic.
The [version 2 report](CONTROLLER_V2.md) and its saved checkpoints remain the reference benchmark.
Use revision `44348e9` to reproduce the original controller behavior with those checkpoints.

The learning policy chooses `follow`, `prepare`, `pass_left`, or `pass_right`; a racing-line
controller executes steering and pedals at 120 Hz. See `IMPLEMENTATION_PLAN.md` for the research
question and `REPORT.md` for measured results and limitations.

## Setup and checks

From the repository root, build physics and install the optional training environment:

```sh
make ai-build
uv pip install --python .venv/bin/python -r src/racing/algorithms/recurrent_overtake/requirements-training.txt
uv run --no-sync task check
```

The requirement file pins the tested Python 3.12 / macOS ARM64 training packages. Base dependencies
remain in the project `uv.lock`. A subsequent exact `uv sync` (including `make ai-build`) can remove
these optional packages; reinstall them afterward. Linux-specific PyTorch/CUDA dependencies are
not frozen by this macOS snapshot. NumPy and Gymnasium are not used by this implementation.

## Reproduce the pilot

All outputs must be under ignored `Build/`. Use fresh training/race directories; training refuses
to overwrite an existing checkpoint. The commands below show how to generate a manifest.
To use the recorded controller study split, pass `Build/racing/controller-v2/scenarios.json`.
The historical study commands in `CONTROLLER_V2.md` predate the controller cleanup.
Use the same manifest for every model and baseline:

```sh
uv run --no-sync python -m racing.algorithms.recurrent_overtake manifest --output Build/racing/recurrent_overtake/pilot
uv run --no-sync python -m racing.algorithms.recurrent_overtake baseline --policy handcoded --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/baselines
uv run --no-sync python -m racing.algorithms.recurrent_overtake train --model dqn --seed 238 --episodes 200 --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/new-dqn
uv run --no-sync python -m racing.algorithms.recurrent_overtake train --model drqn --seed 238 --episodes 200 --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/new-drqn
uv run --no-sync python -m racing.algorithms.recurrent_overtake evaluate --model dqn --checkpoint Build/racing/recurrent_overtake/new-dqn/checkpoint.pt --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/new-evaluation
uv run --no-sync python -m racing.algorithms.recurrent_overtake evaluate --model drqn --checkpoint Build/racing/recurrent_overtake/new-drqn/checkpoint.pt --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/new-evaluation
uv run --no-sync python -m racing.algorithms.recurrent_overtake.comparison --dqn Build/racing/recurrent_overtake/new-evaluation/dqn --drqn Build/racing/recurrent_overtake/new-evaluation/drqn --output Build/racing/recurrent_overtake/new-comparison
```

Repeat baseline runs with `--policy follow` and `--policy random`. For another training seed use
`--seed 239` for both models, keep the same scenario manifest and use fresh output directories.
The comparison checks identical training settings and per-episode held-out scenarios, refuses missing
or extra episodes, and writes paired outcomes, per-defender counts/rates, JSON and a short report.
It does not make a statistical significance claim.

## Controller and data

`Settings` holds the current controller configuration: 0.9 attacker pace, 3.2 m nominal passing clearance,
3 m/s lateral design rate, persistent passing options, 12 s timeout and 9 m merge clearance. Track-room masks,
following/braking guards and abort/merge behavior remain shared across all selectors. Commitment
is represented in the valid-action mask. The controller checks all visible opponents for braking;
the learned tactic features describe the first visible opponent. Multi-car deployment is therefore
a limited integration demonstration beyond the two-car training task.

Each encounter begins with eight seconds of equal-pace warmup. Dedicated warmup and scripted
defender drivers reproduce the original benchmark behavior. Tactical decisions then occur every
60 physics steps (0.5 s). The collector records bounded episodes of observation, mask, chosen action,
discounted reward, duration, next observation/mask and terminal status. Reward is 0.1 times relative
progress minus 0.02 per simulated second, plus 10 for a clean pass or minus 20 for contact/off-track.
Discounting uses gamma 0.99 per tactical interval, including fractional terminal durations.
Clean success requires current clearance, completed merge and both cars remaining active.

The 22 features use fixed physical scales and explicit opponent visibility; no fitted normalization
or defender label is included. Train/evaluation sectors and seeds are disjoint. Scripted `hold`,
`protect_left`, and `protect_right` types train the attacker; `reactive` is initially held out.
The controller, opponent scripts and learning code do not depend on other algorithm directories.

## Learning and artifacts

Both models use a 64-unit encoder and four Q outputs; DRQN adds a 64-unit LSTM. Replay contains
up to 256 complete episodes. Updates sample within-episode windows, up to four burn-in decisions
without gradients, then up to eight learning decisions. Action selection and target maximization
both apply masks. Targets use the collected discounted reward plus `gamma ** duration` bootstrap;
terminal targets do not bootstrap. Training uses Adam (0.0003), batch eight, eight updates per
encounter, target synchronization every 100 updates and gradient norm clipping at 10.

The first quarter of encounters use `hold` at 0.6 pace with a 15 m initial gap. Remaining encounters
use the original training manifest. Exploration decays from 1 to 0.05 over 80% of the budget.
Both models have matching episode and update budgets; actual simulator steps can differ because
policies terminate successful encounters at different times. Logs record those counts separately.

Checkpoints atomically save model/target/optimizer state, architecture, controller, feature encoding,
action order, gamma, training seed, scenario manifest and completed episode count. They support
inference; exact training resume with replay and RNG state is not implemented. Evaluation creates
a fresh hidden state at each encounter and disables exploration. Artifacts and runtime package
snapshots from the measured pilot are under `Build/racing/recurrent_overtake/`.

## DRQN memory study

The behavioral comparison below describes the version 2 controller. For the current
experiment, see [Defender pattern experiment](PATTERN_RESULTS.md).

Run the existing seed 824 and 825 checkpoints on the recorded development scenarios:

```sh
uv run --no-sync python -m racing.algorithms.recurrent_overtake.memory_study --output Build/racing/drqn-memory-study
```

Each start runs twice, with accumulated LSTM state and with both state tensors reset at
every decision. Both variants rank the same observation and mask at each step of each
rollout. The first entry in each saved choice pair uses accumulated state and the second
uses zero state. The study excludes forced actions and reports wait versus attempt counts
when both groups are available. It counts left/right changes when both policies choose to
pass and both directions are valid. The held-out split stays reserved for final evaluation.

## Full races and policy integration

```sh
uv run --no-sync python -m racing.algorithms.recurrent_overtake race --policy handcoded --racers 3 --laps 3 --output Build/racing/recurrent_overtake/new-baseline-race
uv run --no-sync python -m racing.algorithms.recurrent_overtake race --checkpoint Build/racing/recurrent_overtake/new-drqn/checkpoint.pt --racers 3 --laps 3 --output Build/racing/recurrent_overtake/new-drqn-race
```

For an existing race configuration use algorithm
`racing.algorithms.recurrent_overtake.inference:make_driver` with exactly one parameter:
`{"checkpoint": "Build/racing/recurrent_overtake/new-drqn/checkpoint.pt"}` or
`{"policy": "handcoded"}`. A new driver/reset creates fresh recurrent and feature-history state.
Tests cover collection determinism, split isolation, absent opponents, commitment and aborts,
masked/terminal targets, weight changes, checkpoint reload, and comparison provenance guards.
