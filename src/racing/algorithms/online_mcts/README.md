# Online MCTS racing

This prototype uses 50 full-track racing lines, two speed modes and online belief-tree search every 0.1 seconds. Simulator code and assets are unchanged. The latest experiment subtracts 30 km/h from every unboosted target speed and assigns the speed profile automatically from a 500 m distance threshold. Repeated overtaking remains unresolved.

## State, actions and observations

The physical state includes station, speed, source and target lines, blend progress, lateral residual and speed mode. The controller reads its own native position, heading and vehicle state. A line index alone cannot describe the physical transition.

Each opponent has a separate categorical belief over all 50 hidden line IDs. The policy reads only the opponent's identity and x/y position. Track projection estimates station and lateral position. Physical x/y displacement between observations estimates speed and world velocity. Successive lateral positions estimate lateral motion. A Gaussian lateral-position likelihood uses calibrated native execution traces, with 0.9 m standard deviation and uniform probability diffusion at 0.15/sec. Observations are exact and cover all active cars. The likelihood describes tracking and model error. These independent beliefs omit source/target blend pairs and correlations.

There are 100 logical line/profile combinations, `line + 50 * mode`, with at most 50 legal actions in a state. Profile choice is automatic. If another active car is ahead by more than 0 and at most 500 m along the track, the target is `min(native_target, 352 km/h)`. Otherwise the target is `max(0, min(native_target, 320 km/h) - 30 km/h)`. Thus the unboosted straight target tops out at 290 km/h, and a 150 km/h corner target becomes 120 km/h. Boosted profiles are unchanged. These are target speeds; acceleration, braking and collision avoidance still constrain actual speed.

The planner chooses geometry and cannot voluntarily use the slower profile while boost is available. Execution updates eligibility every physics tick, independently of the 0.1-second planning schedule. `--boost-distance-m` changes the distance threshold and `--normal-speed-penalty-kmh` changes the pointwise offset. Set the latter to 0 for a caps-only control.

Geometry changes follow quintic blends over at least 60 m and two seconds of initial-speed travel. Tracking, heading and grip constrain transitions. Grip checks cover the beginning, middle and end of a transition. The automatic speed profile can change during a blend, but the car must complete that blend before selecting another geometry. There is no additional tactical hold timer.

## Search

The planner uses POMCP-style root sampling and UCT over action/observation histories, following [Silver and Veness, 2010](https://proceedings.neurips.cc/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf). Each simulation samples hidden opponent line IDs from current beliefs. Future x/y observations, quantized to 1.5 m cells, branch the tree. Python maintains the external categorical filter. This is an approximate POMDP planner with no convergence claim for the native simulator.

The default is 16 simulations over six seconds. Progressive widening admits approximately `2 * sqrt(visits)` actions. The reference line and current target are considered first when feasible. Locally equivalent alternatives are pruned; the remaining order mixes a speed prior with random alternatives. Rollouts prefer the reference line whenever feasible. Single-action roots stop after one simulation, and the tree has at most 17 history nodes at the default budget.

Each simulation also evaluates that reference-line rollout policy from the same sampled initial hidden state. Search first proposes its most visited root action. It uses the proposal only when its estimated value exceeds the mean reference-rollout value; otherwise it follows the reference policy. This conservative fallback prevents finite-budget exploration costs from making a good reference policy appear worse than a barely explored switch. It adds rollout work, can suppress useful attacks, and does not guarantee improvement in the real simulator. Decision logs retain both the tree proposal and baseline value.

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

| Run | Flying laps, seconds | Finished | Contacts | Clean passes |
| --- | --- | ---: | ---: | ---: |
| Default 16 simulations, seed 19, penalty 30 | 95.609–97.624 | 2 | 0 | 1 corner |
| Default 16 simulations, seed 7, penalty 30 | 95.607–96.172 | 2 | 0 | 0 |
| 16 simulations, seed 19, penalty 0 | 84.001–84.003 | 2 | 0 | 0 |
| Fixed reference, seed 19, penalty 30 | 95.607–95.615 | 2 | 0 | 0 |
| 64 simulations, seed 19, penalty 30 | 95.615–96.638 | 2 | 0 | 0 |
| 64 simulations, seed 7, penalty 30 | 95.607–96.458 | 2 | 0 | 0 |

Both default races completed six valid car-laps each without contact. In seed 19, car 2 passed car 1 at 133.242 seconds, with 5.12 m longitudinal clearance and 2.97 m lateral separation at the counted event. Tracking recovery was inactive around the pass. The former leader never passed back, despite remaining boost-eligible throughout the rest of the race while both cars were active. It returned to reference following and remained limited by traffic.

The same corner pass occurred at 133.25 seconds in a separate synchronized 4 ms run with a 64-simulation ceiling. Its worst frame was 11.72 ms; synchronized seed 7 had no passes and peaked at 12.12 ms. The fixed 16-simulation default peaked at 11.16 ms in seed 19 and 9.95 ms in seed 7, excluding rendering. It avoids wall-clock-dependent search cutoffs. Higher search counts did not improve these two seeds. This is a small inference-budget comparison, not evidence that 16 simulations are generally optimal.

At the same 16-simulation budget, removing the penalty produced roughly 84-second flying laps and no passes in seed 19. Fixed-reference driving with the penalty also had no passes. The handicap therefore creates a usable passing opportunity for the tested planner, but does not establish frequent overtaking. The separate zero-penalty 352 km/h qualifying controls still retain 81.514-second flying laps.

Shared arrays occupy 4.02 MB. The full archive includes settings, frame timings, process RSS, sampled machine memory, storage use and failed early controls. Use `--budget-ms 4` for an optional soft deadline; it can overshoot by one tree simulation and reference rollout. Timings exclude rendering, and deadline runs depend on host scheduling.

Watch the [pointwise-penalty report and corner-pass replay](http://darkmac:1516/cs238-mcts-penalty.html) or the [same-build zero-penalty control](http://darkmac:1516/cs238-mcts-penalty-control.html). The [previous caps-only report](http://darkmac:1516/cs238-mcts-500.html) remains a historical comparison.

## Run

```sh
make mcts-race ARGS='--seed 19 --output Build/online-mcts/my-seed-19'
make mcts-race ARGS='--seed 19 --synchronized --budget-ms 4 --output Build/online-mcts/my-deadline-run'
make mcts-race ARGS='--normal-speed-penalty-kmh 0 --output Build/online-mcts/my-caps-control'
make mcts-race ARGS='--cars 1 --normal-speed-kmh 352 --boost-speed-kmh 352 --normal-speed-penalty-kmh 0 --output Build/online-mcts/my-qualifying-control'
make python-check
```

Use an empty output directory. Cold runs generate and validate the line bank and calibrate native execution traces; subsequent runs reuse input-hashed caches. `--fixed` disables search for a control run. `--trajectories` permits 4–50 geometries. Iterations, horizon, reward, switch cost and opponent switch hazard support controlled experiments. Use fixed counts to compare seeds and a deadline to assess inference cost.

Each run records configuration, race/trajectory CSVs, all 50 belief probabilities, pass events and decision diagnostics. Race telemetry includes raw profile and effective target speeds, collision/recovery limits, tracking error, blend fraction and control inputs. Decision telemetry includes tree proposals, baseline values, root values/visits and one-step forecast errors. Keep valid completed laps separate from valid completed stints.

Experiments run serially under the existing kernel memory guard, with no job swap and an early stop at 9.8 GB measured machine usage. The archived measurements include sampled machine memory and aggregate additional storage across both experiment worktrees, bounded by the user's 10 GB memory and 5 GB storage limits. Neither 16-car runtime nor rendering performance has been validated.

## Remaining work

Passing remains inconsistent, and the former leader does not yet mount a successful counterattack. The rollout policy returns to the reference whenever feasible, which may undervalue staying on a passing line long enough to finish an attack. Compare complete passing maneuvers against following the reference with matched hidden-state samples, and validate switch predictions against native steering/yaw transients. The model currently shares one set of fast fixed-line execution traces between speed modes. Slower cornering changes tracking, so mode-specific execution calibration is another important control. Preserve fast-profile qualifying pace and collision-free stints when evaluating passing frequency.

This branch is stacked on PR #2, which supplies the existing simulator bridge, trajectory generation and qualifying controller. The new policy does not run the previous offline value iteration.
