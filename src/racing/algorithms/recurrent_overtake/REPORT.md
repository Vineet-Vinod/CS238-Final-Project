# Independent recurrent overtaking pilot: measured results

Historical version-1 results. For the current controller, see [CONTROLLER_V2.md](CONTROLLER_V2.md).

Implemented and run on Python 3.12.14, PyTorch 2.15.0, macOS ARM64. The simulator and native physics were not changed. The code uses only shared racing helpers and this algorithm directory.

## Finding

This pilot does **not establish a benefit from memory**. At training seed 238, DRQN made one clean pass versus zero for DQN on 24 held-out encounters. At seed 239, both made zero. The hand-coded baseline also made one clean pass. All evaluated policies had zero contacts and off-track episodes. The positive difference was small, occurred only against a hold defender, and did not repeat across training seeds.

## Matched design and checks

Both networks trained for 200 encounters and 1,600 optimizer updates per seed, with identical features, controller, action masks, reward, scenario manifest, exploration schedule and curriculum. Episodes terminate early on success, so actual simulator step counts differ. The first 50 encounters used an easier hold defender; the rest used the original training scenarios. Model selection did not use held-out outcomes: the final checkpoint of each run was evaluated.

Each evaluation uses the same 24 scenarios (six per defender type), with reactive excluded from training. The two training seeds reuse those scenarios; they are not 48 distinct held-out cases. Evaluation disables exploration and resets recurrent state at every encounter. The comparison tool verified matching checkpoint provenance and scenarios.

All 29 tests passed, including masked and terminal targets, finite weight updates, checkpoint reload, collector determinism, commitment/abort behavior, split isolation and comparison rejection cases. Mypy and Ruff passed. Four-encounter smoke runs produced finite losses before larger training. All losses in all four 200-encounter runs were finite.

## Held-out outcomes

| Policy | Training seed | Clean / any passes | Failures to pass | Contacts | Off track | Mean relative gain (m) | Mean encounter seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| follow | — | 0/24 / 0/24 | 24 | 0 | 0 | 9.98 | 65.02 |
| random | — | 0/24 / 0/24 | 24 | 0 | 0 | 5.65 | 65.02 |
| handcoded | — | 1/24 / 1/24 | 23 | 0 | 0 | 19.48 | 64.79 |
| dqn | 238 | 0/24 / 0/24 | 24 | 0 | 0 | 12.56 | 65.02 |
| drqn | 238 | 1/24 / 1/24 | 23 | 0 | 0 | 18.08 | 64.79 |
| dqn | 239 | 0/24 / 0/24 | 24 | 0 | 0 | 14.64 | 65.02 |
| drqn | 239 | 0/24 / 0/24 | 24 | 0 | 0 | 14.08 | 65.02 |

One pass out of 24 is 4.17%; zero out of 24 is 0%. Contact and off-track rates are 0% in this finite sample. Timeouts remain failures, even with positive relative gain.

### Clean passes by defender

| Training seed | Defender | DQN | DRQN |
|---|---|---:|---:|
| 238 | hold | 0/6 | 1/6 |
| 238 | protect_left | 0/6 | 0/6 |
| 238 | protect_right | 0/6 | 0/6 |
| 238 | reactive | 0/6 | 0/6 |
| 239 | hold | 0/6 | 0/6 |
| 239 | protect_left | 0/6 | 0/6 |
| 239 | protect_right | 0/6 | 0/6 |
| 239 | reactive | 0/6 | 0/6 |

All per-defender contact and off-track counts are zero. Neither learned policy passed a defending or unseen reactive opponent in the held-out sample.

## Training runtime and sample counts

| Seed | Model | Encounters | Physics steps (including warmup) | Clean training passes | Wall seconds |
|---|---|---:|---:|---:|---:|
| 238 | dqn | 200 | 1,746,305 | 1 | 130.61 |
| 238 | drqn | 200 | 1,712,892 | 10 | 136.76 |
| 239 | dqn | 200 | 1,689,710 | 11 | 126.60 |
| 239 | drqn | 200 | 1,711,870 | 8 | 136.24 |

The smoke runs simulated 35,048 physics steps each in approximately 3.4 seconds before the 200-encounter budget was chosen. Runtime is machine-specific and is not evidence of sample efficiency.

## Full races

| Checkpoint seed | Model | Cars finishing three laps | Contacts | Failures |
|---|---|---:|---:|---:|
| 238 | dqn | 3/3 | 0 | 0 |
| 238 | drqn | 3/3 | 0 | 0 |
| 239 | dqn | 3/3 | 0 | 0 |
| 239 | drqn | 3/3 | 0 | 0 |

The tactical hand-coded baseline also finished a three-car, three-lap race without contact or failures. These races exercise sustained driving and merges; they are limited integration demonstrations, not proof of general multi-agent overtaking skill.

## Diagnostics and limits

- Successful learning examples remain sparse: only 1, 10, 11 and 8 clean passes occurred in the four training runs. This can limit both DQN and DRQN.
- In the seed-238 DRQN evaluation, at least one passing action was available at roughly 46–49% of tactical decisions, depending on defender type. Masks do not remove every opportunity, but narrow corridors, aborts and actuator constraints can still dominate outcomes.
- Defender types are hidden and scripts show/return from defensive moves, but this experiment has not demonstrated that long history is needed to identify intent. Both networks already receive a one-decision lane-change feature. A next experiment should verify that histories distinguish policies beyond this short cue before attributing differences to an LSTM.
- Training uses two cars. The neural features describe the first visible opponent, while braking guards inspect all opponents. The three-car race check does not establish robust reasoning about several opponents.
- Two training seeds, six encounters per defender and one circuit are small samples. Zero observed contact does not establish a safety guarantee. No advantage over the hand-coded baseline or unseen defenders was demonstrated.
- The optional macOS training package snapshot is pinned separately from the base uv lockfile because project-wide package resolution remained unavailable in this shell. Linux-specific PyTorch dependencies were not validated.

## Artifacts and next research step

All raw artifacts are under ignored `Build/racing/recurrent_overtake/`:

- `pilot/scenarios.json`: fixed training/evaluation manifest.
- `pilot-{dqn,drqn}-200/checkpoint.pt` and `pilot-{dqn,drqn}-seed239-200/checkpoint.pt`: four trained checkpoints with metadata and training logs.
- `evaluation-200/` and `evaluation-seed239-200/`: per-encounter transitions, per-defender summaries, counts and rates.
- `comparison-200/` and `comparison-seed239-200/`: verified paired comparisons and short reports.
- `race-{dqn,drqn}-200/` and `race-{dqn,drqn}-seed239-200/`: full-race configurations, telemetry and results.
- `controller-feasibility.json` and `feasibility-*.json`: twelve development cases, four clean forced passes and zero contact/off-track events in the final feasible set; these are not held-out results.
- `runtime.json` and `runtime-requirements.txt`: platform and installed package snapshots.

The pilot is implemented and locally verified. The next research step is to create new development-only encounters with observable intent histories and more feasible passing opportunities, then preregister a new held-out split before changing the controller or curriculum. Preserve these results as the first pilot rather than tuning against these 24 evaluation cases.

Remote publication is pending: SSH cannot resolve the local user identity, HTTPS cannot resolve GitHub in this shell, and the connected GitHub tool returned 404 for the repository. Latest-remote-main verification, push and PR creation have not been completed.

## External system comparison

A subsequent matched evaluation of JT's pinned packaged tabular policy is recorded in `JT_COMPARISON.md`. At capped attack/pass pace 0.9 it made 17/24 clean merged passes with 6/24 contact episodes; our best checkpoint made 1/24 with no contact. This compares complete driving systems and does not change the memory-ablation result above.
