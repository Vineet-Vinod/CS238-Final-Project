# Independent recurrent overtaking pilot

Implementation in progress on `arjun/dev`; see `IMPLEMENTATION_PLAN.md` for the full objective.
No imports or copied implementation from other algorithm directories are used.

Implemented so far:

- Tactical racing-line offsets, track-room action masks, commitment, abort and merge logic, following guard.
- Scripted hold/protect-left/protect-right/reactive defenders; hidden type is not an observation feature.
- Twenty-two fixed-scale observation features with explicit visibility and episode-local lane history.
- Deterministic training/evaluation manifest with disjoint seeds and sectors; reactive is held out.
- Warmed encounters, bounded tactical transitions, discounted rewards, termination and safety metrics.
- Follow, forced-side, random-valid and hand-coded selectors.

Run a forced-tactic encounter from the repository root:

```sh
bash tools/unreal.sh native uv run --no-sync python -m racing.algorithms.recurrent_overtake.encounters --policy pass_right
uv run --no-sync pytest -q src/tests src/racing/algorithms/recurrent_overtake/test_encounters.py
```

Settings are in the frozen `Settings` dataclass; the default tactical interval is 60 physics steps
(0.5 seconds). An episode begins with eight seconds of equal-pace warmup. The attacker then uses
0.9 pace. The collector accumulates discounted physics-step progress reward, a time cost, and a
terminal clean-pass bonus or contact/off-track penalty. A clean pass requires clearance and merge;
timeouts remain failures, even when relative progress is positive.

Development feasibility results and full transition traces are under ignored
`Build/racing/recurrent_overtake/`. These are controller-development cases, not held-out research
results. Easy cases use a 0.6-pace hold defender and a 15 m initial gap. More difficult 0.7-pace
cases have produced safe timeouts; an earlier faster offset implementation also produced track-limit
failures. Do not infer general safety or learning performance from the small feasibility set.

Still required before the full plan is complete:

1. Expand controller/defender validation beyond the passing feasibility, commitment/abort and full-race checks.
2. Compare trained models against the completed frozen-manifest baseline evaluations.
3. Install the optional learning dependency and execute the implemented DQN/DRQN training, replay,
   checkpoint and inference paths. Move the optional requirement into the frozen project lockfile.
4. Train smoke runs and a measured larger budget; evaluate held-out scenarios and multi-lap races.
5. Produce the memory comparison report with counts, safety costs and limitations.

The first attempt to install optional PyTorch failed because this execution environment could not
resolve PyPI. No dependency metadata or lockfile changes were left by that failed command.

Training and evaluation commands (implemented; neural execution awaits PyTorch):

```sh
uv pip install --python .venv/bin/python -r src/racing/algorithms/recurrent_overtake/requirements-training.txt
uv run --no-sync python -m racing.algorithms.recurrent_overtake manifest --output Build/racing/recurrent_overtake/pilot
uv run --no-sync python -m racing.algorithms.recurrent_overtake baseline --policy handcoded --output Build/racing/recurrent_overtake/pilot
uv run --no-sync python -m racing.algorithms.recurrent_overtake train --model dqn --episodes 200 --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/dqn
uv run --no-sync python -m racing.algorithms.recurrent_overtake train --model drqn --episodes 200 --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/drqn
uv run --no-sync python -m racing.algorithms.recurrent_overtake evaluate --model drqn --checkpoint Build/racing/recurrent_overtake/drqn/checkpoint.pt --manifest Build/racing/recurrent_overtake/pilot/scenarios.json --output Build/racing/recurrent_overtake/evaluation
```

Repeat evaluation with `--model dqn` and its checkpoint on the same manifest. Each encounter gets a
fresh policy hidden state. Training logs include the curriculum, losses, action counts, simulator
steps and timing. Checkpoints include weights, optimizer and target state, feature encoding, action
order, controller settings and scenario configuration. They are inference checkpoints; exact training
resume including replay and RNG state is not yet implemented.

For regular race sessions use algorithm
`racing.algorithms.recurrent_overtake.inference:make_driver` with
`parameters={"checkpoint": "Build/racing/recurrent_overtake/drqn/checkpoint.pt"}`.
The factory creates a fresh hidden state for each driver/reset.

Full-race validation uses the same decision cadence and controller as encounters:

```sh
uv run --no-sync python -m racing.algorithms.recurrent_overtake race --policy handcoded --racers 3 --laps 3 --output Build/racing/recurrent_overtake/new-baseline-race
uv run --no-sync python -m racing.algorithms.recurrent_overtake race --checkpoint Build/racing/recurrent_overtake/drqn/checkpoint.pt --racers 3 --laps 3 --output Build/racing/recurrent_overtake/new-drqn-race
```

Choose a fresh output directory for each full race. On the first baseline run, all three tactical
hand-coded drivers completed three laps without contact or retirement. This validates the baseline
integration; trained-policy full-race behavior still awaits a trained checkpoint.

After both learned evaluations finish, produce the descriptive memory comparison:

```sh
uv run --no-sync python -m racing.algorithms.recurrent_overtake.comparison --dqn Build/racing/recurrent_overtake/evaluation/dqn --drqn Build/racing/recurrent_overtake/evaluation/drqn --output Build/racing/recurrent_overtake/comparison
```

The comparison checks checkpoint training provenance and identical per-episode scenarios before
writing JSON and a short report. It refuses incomplete evaluations or different training settings,
seeds or episode budgets. Use evaluations produced by the current version, which records training
provenance in `results.json`. Synthetic unit-test fixtures exercise these guards; they are not pilot
results. Actual neural comparison results remain pending dependency installation and training.
