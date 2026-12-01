# Online MCTS racing

This prototype uses 50 full-track racing lines, two speed modes and online belief-tree search every 0.1 seconds. Simulator code and assets are unchanged. The current planner evaluates complete passing maneuvers against an incumbent policy with matched hidden-state samples and future randomness. It can retake the lead, although passing frequency still varies across seeds.

## State, actions and observations

The physical state includes station, speed, source and target lines, blend progress, lateral residual and speed mode. The controller reads its own native position, heading and vehicle state. A line index alone cannot describe the physical transition.

Each opponent has a separate categorical belief over all 50 hidden line IDs. The policy reads only the opponent's identity and x/y position. Track projection estimates station and lateral position. Physical x/y displacement between observations estimates speed and world velocity. Successive lateral positions estimate lateral motion. A Gaussian lateral-position likelihood uses calibrated native execution traces, with 0.9 m standard deviation and uniform probability diffusion at 0.15/sec. Observations are exact and cover all active cars. The likelihood describes tracking and model error. These independent beliefs omit source/target blend pairs and correlations.

There are 100 logical line/profile combinations, `line + 50 * mode`, with at most 50 legal actions in a state. Profile choice is automatic. If another active car is ahead by more than 0 and at most 500 m along the track, the target is `min(native_target, 352 km/h)`. Otherwise the target is `max(0, min(native_target, 320 km/h) - 30 km/h)`. Thus the unboosted straight target tops out at 290 km/h, and a 150 km/h corner target becomes 120 km/h. Boosted profiles are unchanged. These are target speeds; acceleration, braking and collision avoidance still constrain actual speed.

The planner chooses geometry and cannot voluntarily use the slower profile while boost is available. Execution updates eligibility every physics tick, independently of the 0.1-second planning schedule. `--boost-distance-m` changes the distance threshold and `--normal-speed-penalty-kmh` changes the pointwise offset. Set the latter to 0 for a caps-only control.

Geometry changes follow quintic blends over at least 60 m and two seconds of initial-speed travel. Tracking, heading and grip constrain transitions. Grip checks cover the beginning, middle and end of a transition. The automatic speed profile can change during a blend, but the car must complete that blend before selecting another geometry. There is no additional tactical hold timer.

## Search

The planner uses POMCP-style root sampling and UCT over action/observation histories, following [Silver and Veness, 2010](https://proceedings.neurips.cc/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf). Each simulation samples hidden opponent line IDs from current beliefs. Future x/y observations, quantized to 1.5 m cells, branch the tree. Python maintains the external categorical filter. This is an approximate POMDP planner with no convergence claim for the native simulator.

The default is 16 tree simulations over six seconds. Progressive widening admits approximately `2 * sqrt(visits)` actions. The incumbent action, reference line and current target are considered first when feasible. Locally equivalent alternatives are pruned; the remaining order mixes a speed prior with random alternatives. Single-action roots stop after one simulation, and the tree has at most 17 history nodes at the default budget.

The rollout policy completes a maneuver. While a physical blend is active it follows the target. Once off the reference, it keeps that line if another car occupies the reference corridor ahead or is too close behind for a merge. Rear clearance includes the 6.5 m body margin and the closing distance over the proposed blend plus reaction time. When the corridor is clear and the transition is feasible, it returns to the reference. This is a rollout/incumbent policy; a verified alternative may still abort an attack. It adds no execution hold timer.

MCTS supplies up to three visited root alternatives, including its most visited alternative and the highest-valued other proposals. Each candidate means taking that first action and then following the maneuver policy. The incumbent follows the same policy from the current state. They are compared over three shared root particles, with identical future random draws. The comparison excludes tree exploration costs. Candidate actions can legitimately change other cars' reactions, but the underlying random disturbances are coupled.

The chosen proposal must have positive mean advantage over the incumbent, with at least two completed comparison particles. Otherwise the incumbent continues. This replaces the old comparison between an exploratory tree average and a fixed reference rollout. The finite-horizon model and small sample panel do not guarantee improvement or safety in the real simulator.

With a wall deadline, half the budget is reserved for tree search and the rest for paired evaluation. The clock is checked after complete comparison panels, so the deadline is soft. Frames and decision timings include this verification work. Lane-only overlap checks avoid reconstructing full positions/headings, current poses are reused within a transition step, and each panel computes its shared baseline only once. Fixed-budget replay traces are identical before and after these performance changes.

Rewards are 0.04 per metre of progress, +2 per completed pass with 5 m clearance, -2 for losing that position, -500 for predicted contact, and `-(0.8 + 0.01 * lateral_change²)` for a line change. The discount time constant is 12 seconds. There are no cooperative yielding roles or clearance bonuses.

The generative model uses native fixed-line telemetry for geometry, speed and station rate, plus longitudinal engine/braking dynamics and grip-limited blends. Opponents initially follow observed motion. After two seconds they may change target with a 0.15/sec Poisson hazard, a uniformly sampled candidate and feasibility checks. `--opponent-switch-rate` changes this hazard separately from the filter's diffusion. Opponents use their highest eligible speed mode in the model. Their actual MCTS policy and full steering/yaw transients are not simulated.

## Recovery and collision handling

The old recovery target was `current_speed - 2 * excess_tracking_error`. Repeating that at 120 Hz kept subtracting speed while tracking error remained positive. In the recorded seed-19 pass, the native line target was about 243 km/h, yet recovery demanded about 71 km/h and the car was still braking at 85 km/h. The collision limit was much higher, so this was a recovery feedback problem.

Recovery now uses `line_target - 6 * excess_tracking_error`, capped by the legal speed mode. The fixed profile anchor avoids cumulative braking. The stronger proportional correction handles tracking errors without depending on the previously reduced speed. Both the executor and rollout model use this rule. Tight corners still use their native speeds; there is no artificial minimum racing speed.

A position-belief shield retains native stopping-distance braking, with a 6.5 m body margin and 0.2 s reaction allowance. It also checks measured lateral convergence over the next second, using velocities estimated from positions. Below 30 m separation it uses direct longitudinal geometry instead of mixing native and projected stations. The model checks close-range geometry and future lane overlap over the same horizon. Collision avoidance therefore comes from both search and the execution shield. Fixed-line validation alone does not establish switch or multi-car safety.

The first penalty runs exposed another estimation bug. Differencing projected station near a corner could estimate the leader at about 158 km/h when its physical speed was about 87 km/h. A projected station gap of roughly 7.7 m also corresponded to only 5.5 m along the follower's heading. Both seeds rear-ended the leader around 15 seconds. Physical-displacement speed estimates and close-range geometric gaps corrected those failures without reading hidden opponent kinematics.

## Measured results

`results.json` stores configurations, native library hashes, completed stints, failures and timing measurements. Prior-version and development controls are labeled separately. Provisional stale-library results from the earlier implementation remain excluded.

All 50 geometries passed three native laps individually. Their fastest flying laps range from 81.503 to 86.167 seconds, with at least 0.309 m pairwise RMS separation around the lap. Lines can share local sections.

| Fixed-budget run | Finished | Contacts | Clean passes | Pass backs |
| --- | ---: | ---: | ---: | ---: |
| Seed 19 | 2 | 0 | 3 straight passes | 2 |
| Seed 7 | 2 | 0 | 1 straight pass | 0 |
| Seed 41 | 2 | 0 | 1 corner pass | 0 |

All three seeds completed six valid car-laps each. In seed 19, car 2 passed at 80.35 s, car 1 passed back at 176.758 s, and car 2 retook the lead at 272.283 s. Tracking recovery was inactive around these passes. Before this change, the same seed and reward completed one pass and no pass backs. Seed 7's only pass came at 272.725 s, close to the finish. Seed 41 passed earlier but did not produce a counterattack, so consistent overtaking remains work.

The overtaking bonus remains 2 and losing a position still costs 2. No larger reward was needed to obtain the seed-19 pass backs. The zero-position-reward control removes both the pass bonus and loss penalty. Both cars retired after contact at 272.017 s. That failure is retained separately and is not a valid clean-pass-rate comparison.

The zero-penalty 352 km/h qualifying controls retain the saved fast profile. The racing profile still applies the requested 30 km/h handicap outside the boost window. Its slower race laps are intentional; transition costs also affect pace.

Shared arrays occupy 4.02 MB. In the final measurements, fixed-count frame p99/max were 12.79/26.02 ms for seed 19, 12.86/26.88 ms for seed 7, and 21.89/48.25 ms for seed 41. The synchronized 4 ms run completed cleanly with one pass, at 12.90/19.24 ms p99/max. Exact timings and resource measurements are in `results.json`, including earlier slow timing runs. Runtime varies with machine conditions, and fixed iteration counts do not guarantee a rendering frame rate. `--budget-ms 4` supplies an optional soft deadline. Rendering is excluded from all reported planner/frame timings.

Watch the [passing and pass-back replay](http://darkmac:1516/cs238-mcts-passing.html). The [previous policy report](http://darkmac:1516/cs238-mcts-penalty.html) retains the earlier one-pass result.

## Run

```sh
make mcts-race ARGS='--seed 19 --output Build/online-mcts/my-seed-19'
make mcts-race ARGS='--seed 19 --synchronized --budget-ms 4 --output Build/online-mcts/my-deadline-run'
make mcts-race ARGS='--normal-speed-penalty-kmh 0 --output Build/online-mcts/my-caps-control'
make mcts-race ARGS='--cars 1 --normal-speed-kmh 352 --boost-speed-kmh 352 --normal-speed-penalty-kmh 0 --output Build/online-mcts/my-qualifying-control'
make python-check
```

Use an empty output directory. Cold runs generate and validate the line bank and calibrate native execution traces; subsequent runs reuse input-hashed caches. `--fixed` disables search for a control run. `--trajectories` permits 4–50 geometries. Iterations, horizon, reward, switch cost and opponent switch hazard support controlled experiments. Use fixed counts to compare seeds and a deadline to assess inference cost.

Each run records configuration, race/trajectory CSVs, all 50 belief probabilities, pass events and decision diagnostics. Race telemetry includes raw profile and effective target speeds, collision/recovery limits, tracking error, blend fraction and control inputs. Decision telemetry separates exploratory tree values from candidate-policy values, and records the incumbent value, number of completed comparison particles, proposals, visits and one-step forecast errors. `NativePlanner.compare` exposes seeded paired counterfactuals; `predict(..., follow_policy=True)` follows the maneuver policy after the first action. Keep valid completed laps separate from valid completed stints.

Experiments run serially under the existing kernel memory guard, with no job swap and an early stop at 9.8 GB measured machine usage. The archived measurements include sampled machine memory and aggregate additional storage across both experiment worktrees, bounded by the user's 10 GB memory and 5 GB storage limits. Sampled machine memory peaked at 5.57 GB during this revision; additional experiment storage is about 4.02 GB. Neither 16-car runtime nor rendering performance has been validated.

## Remaining work

Counterattacks now occur, but not in every seed. The model still shares fast execution traces between profiles, although slower cornering changes tracking. Opponent future line changes use a uniform hazard rather than the actual opponent planner. Mode-specific execution calibration, better opponent forecasts and more seeds are needed before claiming reliable close racing. The three-particle verification panel is a compute tradeoff, not a safety proof.

This branch is stacked on PR #2, which supplies the existing simulator bridge, trajectory generation and qualifying controller. The new policy does not run the previous offline value iteration.
