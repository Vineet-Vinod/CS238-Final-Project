# Controller version 2: independent passing improvement

Only our Python driving logic changed. The simulator, native physics, track, shared racing-line helper, and graphical presentation were not modified. The work stays on `arjun/dev` and does not import or copy JT's controller into our algorithm.

## Outcome

On a fresh 48-case held-out set, the same hand-coded tactic selector improved from **2/48 clean passes (4.2%)** with the original controller to **34/48 (70.8%)** with version 2. The new controller had one contact episode (2.1%); the old controller had none. Both had two episodes where the frozen scripted defender left the track. The controlled before/after comparison changes the controller and its action masks while keeping the tactic-selection rule, scenarios, physics and opponent implementation fixed.

After retraining, four neural policies made **30–34 clean passes out of 48** with one contact episode each. This is a substantial practical improvement, but neither memory nor neural tactic selection showed an advantage over the new hand-coded selector. JT's capped system remains stronger at passing, with more contacts.

## What changed

- A quintic path transitions from the current offset to a passing or merge target over track distance. Its endpoints have zero slope/acceleration, and tangent interpolation and local track-room clipping keep target points coherent around corners and across the lap boundary.
- Passing targets account for the visible opponent's lateral position. When a defender is sufficiently off-line, a pass can use the saved racing line instead of insisting on a fixed offset to that same side.
- The blanket 7.5% speed reduction at a 3 m offset was removed. The controller instead limits speed where the new path adds curvature. This is a practical added-curvature budget, not a formal vehicle-constraint guarantee.
- Following uses a 0.20 s headway plus standing clearance and a closing-speed-squared braking allowance. The original 0.65 s setting often prevented the attacker from approaching a pass opportunity.
- The safety guard checks the predicted lane corridor over 0.6 s. Distant vehicles are compared relative to the racing line; nearby vehicles use physical lane coordinates and heading-dependent footprint padding. Opponent lateral motion is filtered to reduce false alarms from coordinate/tracking noise.
- A chosen pass persists until clearance, a safety/mask abort, or a 12 s timeout. The tactic selector cannot switch directly across the opponent or cancel the pass every half second. A merge waits while the cars overlap longitudinally.
- Episode diagnostics record shield interventions, passing steps, pass starts, merge waits and mask/room, timeout or policy abort events. Success requires both 9 m current clearance and an actual lane position within 1 m of the saved line, as well as the controller returning its target to the line.

Current default controller parameters: version 2, maximum pace 0.9, nominal passing clearance 3.2 m, lateral design rate 3 m/s, headway 0.20 s, merge clearance 9 m and pass timeout 12 s. The spatial ramp is sized from speed at planning time; the design rate is not a hard bound during later acceleration.

## Experiment discipline

The complete new manifest was generated before controller tuning: 20 passive development encounters, 24 mixed development encounters, 48 training scenarios and 48 held-out evaluation scenarios. Development/training starts and held-out starts use different regions and distinct seeds. The original exposed 24-case evaluation set was not used for tuning this controller.

Eight development candidates were explored, including prediction variants that were too conservative and reduced pass rates. The final candidate achieved **18/20 passive passes** and **17/24 mixed passes**, with zero contact and off-track events in both development groups. This exceeded the proposed 70% passive-pass / at-most-5%-contact gate. It was then frozen before retraining or reading held-out outcomes. `frozen-controller.json` records its settings and source hashes; those hashes were verified after training.

Warmup and scripted defenders retain the original version-1 behavior. Both revisions receive the same eight-second warmup. `controller_study.py` loads our old controller from Git commit `d0b59e6`, redirecting only its private imports and adding the common physical merge check to its collector. It does not alter the old controller's behavior. The legacy development rerun still produced 4/20 passes.

## Fresh held-out comparison

All methods below faced the same 48 cases, twelve per defender type. JT and the neural systems were also rerun together with identical physical warmup states verified by the benchmark. Exploration was disabled. JT used its pinned packaged table; neural models used final checkpoints from matching 200-encounter training budgets. They retain different controllers and training histories, so this is a complete-system comparison.

| System | Clean merged passes | Contact episodes | Off-track episodes (either car) |
|---|---:|---:|---:|
| JT, attack/pass cap 0.9 | 39/48 | 6/48 | 0/48 |
| JT, default faster settings | 33/48 | 15/48 | 0/48 |
| DQN, seed 824 | 34/48 | 1/48 | 2/48 |
| DRQN, seed 824 | 34/48 | 1/48 | 2/48 |
| DQN, seed 825 | 32/48 | 1/48 | 2/48 |
| DRQN, seed 825 | 30/48 | 1/48 | 2/48 |

| Defender | JT capped | DQN 824 | DRQN 824 | DQN 825 | DRQN 825 |
|---|---:|---:|---:|---:|---:|
| hold | 12/12 | 11/12 | 11/12 | 9/12 | 7/12 |
| protect_left | 12/12 | 7/12 | 7/12 | 7/12 | 7/12 |
| protect_right | 7/12 | 7/12 | 7/12 | 7/12 | 7/12 |
| reactive | 8/12 | 9/12 | 9/12 | 9/12 | 9/12 |

The contact rate was 2.1% for each of our learned policies, versus 12.5% for JT capped and 31.25% for JT defaults. These are finite-sample observations, not safety guarantees. The two off-track failures in each of our runs were **the defender**, not the attacker: cases 14 and 20 retired the scripted protect-left defender late in the encounter, at the same physics steps for the old and new hand-coded controllers. They were retained as failed encounters for every applicable result. JT often completed the pass earlier, so its encounters ended before those later defender failures. The remaining contact case shows that the guard is still imperfect.

## Training and full races

| Model | Seed | Clean training passes / 200 | Simulator steps including warmup | Updates | Wall seconds |
|---|---:|---:|---:|---:|---:|
| dqn | 824 | 125/200 | 1,195,158 | 1600 | 112.58 |
| drqn | 824 | 139/200 | 1,136,389 | 1600 | 119.45 |
| dqn | 825 | 123/200 | 1,213,360 | 1600 | 118.88 |
| drqn | 825 | 133/200 | 1,174,960 | 1600 | 123.09 |

All losses were finite. Each learned checkpoint completed a three-car, three-lap race: all cars finished, all laps were valid, and no contacts or failures occurred. These are integration checks beyond the two-car training task; they do not establish broad multi-agent competence.

## Validation, compatibility and limits

- All 33 tests, strict mypy and Ruff passed. New tests cover smooth path endpoints/lap wrapping, no-opponent behavior, merge waiting and rejection of old controller checkpoints.
- Version-1 weights are deliberately rejected by the current controller compatibility check. Preserve old checkpoints and run them with their original source revision. Version-2 checkpoints live separately under `Build/racing/controller-v2/`.
- The two neural training seeds share the same 48 evaluation scenarios; there are not 96 unique scenarios. No model/controller tuning followed these held-out results.
- Gains came primarily from executable passing behavior and option persistence. The hand-coded selector matched the best learned result, and DRQN did not consistently improve on DQN.
- Scripted opponent behavior, one circuit, two training seeds and a small sample constrain the conclusions. The single contact needs attention in a future development round. The defender track-limit issue should be repaired and evaluated under a separately frozen protocol, rather than deleting those cases after seeing outcomes.

## Artifacts and reproduction

Artifacts are under ignored `Build/racing/controller-v2/`: `scenarios.json`, development candidate logs, `frozen-controller.json`, `v1-evaluation/`, `v2-evaluation/`, four `pilot-*/checkpoint.pt` files and training logs, `jt-comparison/`, four learned `race-*/` directories, and `failure-diagnostics.json`.

Generate the exact scenario manifest with:

```sh
uv run --no-sync python -m racing.algorithms.recurrent_overtake.controller_study freeze --output Build/racing/controller-v2-reproduction
```

`controller_study development` evaluates the passive development group; `controller_study evaluate` evaluates the frozen evaluation group. Add `--legacy` to load our version-1 controller. Use a fresh output directory or preserve existing result subdirectories, since the tool refuses to overwrite completed results.

Train with the existing CLI using `--manifest Build/racing/controller-v2-reproduction/scenarios.json`, seeds 824 and 825 and 200 encounters per model. Save first-seed outputs as `pilot-dqn-200` / `pilot-drqn-200` and second-seed outputs as `pilot-dqn-seed825-200` / `pilot-drqn-seed825-200` beneath that root. Then compare all systems:

```sh
uv run --no-sync python tools/compare_overtaking.py --manifest Build/racing/controller-v2-reproduction/scenarios.json --checkpoint-root Build/racing/controller-v2-reproduction --seeds 824 825 --output Build/racing/controller-v2-reproduction/jt-comparison
```

Keep new experiments separate from this frozen evaluation set. The implementation and results are local; remote-main verification, push and PR creation still require working GitHub access.
