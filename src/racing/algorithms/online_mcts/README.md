# Online MCTS racing

This prototype uses 50 full-track racing lines, two speed modes and online belief-tree search every 0.1 seconds. Simulator code and assets are unchanged. The latest revision restores qualifying pace and replaces time-gap boost eligibility with a 500 m distance threshold. Repeated overtaking remains unresolved.

## State, actions and observations

The physical state includes station, speed, source and target lines, blend progress, lateral residual and speed mode. The controller reads its own native position, heading and vehicle state. A line index alone cannot describe the physical transition.

Each opponent has a separate categorical belief over all 50 hidden line IDs. The policy reads only the opponent's identity and x/y position. Track projection and successive positions estimate station, speed, lateral motion and world velocity. A Gaussian lateral-position likelihood uses calibrated native execution traces, with 0.9 m standard deviation and uniform probability diffusion at 0.15/sec. Observations are exact and cover all active cars. The likelihood describes tracking and model error. These independent beliefs omit source/target blend pairs and correlations.

There are 100 logical actions, `line + 50 * mode`. The 352 km/h mode is legal when the forward distance along the track to another active car is strictly between 0 and 500 m. Otherwise the cap is 320 km/h. Eligibility is independent of speed, and execution checks it continuously. `--boost-distance-m` changes the threshold. A cap permits speed; the controller still follows the native corner-speed profile.

Geometry changes follow quintic blends over at least 60 m and two seconds of initial-speed travel. Tracking, heading and grip constrain transitions. Grip checks cover the beginning, middle and end of a transition. A car may change speed mode during a blend, but must complete that blend before selecting another geometry. There is no additional tactical hold timer.

## Search

The planner uses POMCP-style root sampling and UCT over action/observation histories, following [Silver and Veness, 2010](https://proceedings.neurips.cc/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf). Each simulation samples hidden opponent line IDs from current beliefs. Future x/y observations, quantized to 1.5 m cells, branch the tree. Python maintains the external categorical filter. This is an approximate POMDP planner with no convergence claim for the native simulator.

The default is 64 simulations over six seconds. Progressive widening admits approximately `2 * sqrt(visits)` actions. The reference line and current target are considered first when feasible. Locally equivalent alternatives are pruned; the remaining order mixes a speed prior with random alternatives. Rollouts prefer the reference line whenever feasible. Single-action roots stop after one simulation, and the tree has at most 65 history nodes at the default budget.

Each simulation also evaluates that reference-line rollout policy from the same sampled initial hidden state. Search first proposes its most visited root action. It uses the proposal only when its estimated value exceeds the mean reference-rollout value; otherwise it follows the reference policy. This conservative fallback prevents finite-budget exploration costs from making a good reference policy appear worse than a barely explored switch. It adds rollout work, can suppress useful attacks, and does not guarantee improvement in the real simulator. Decision logs retain both the tree proposal and baseline value.

Rewards are 0.04 per metre of progress, +2 per completed pass with 5 m clearance, -2 for losing that position, -500 for predicted contact, and `-(0.8 + 0.01 * lateral_change²)` for a line change. The discount time constant is 12 seconds. There are no cooperative yielding roles or clearance bonuses.

The generative model uses native fixed-line telemetry for geometry, speed and station rate, plus longitudinal engine/braking dynamics and grip-limited blends. Opponents initially follow observed motion. After two seconds they may change target with a 0.15/sec Poisson hazard, a uniformly sampled candidate and feasibility checks. `--opponent-switch-rate` changes this hazard separately from the filter's diffusion. Opponents use their highest eligible speed mode in the model. Their actual MCTS policy and full steering/yaw transients are not simulated.

## Recovery and collision handling

The old recovery target was `current_speed - 2 * excess_tracking_error`. Repeating that at 120 Hz kept subtracting speed while tracking error remained positive. In the recorded seed-19 pass, the native line target was about 243 km/h, yet recovery demanded about 71 km/h and the car was still braking at 85 km/h. The collision limit was much higher, so this was a recovery feedback problem.

Recovery now uses `line_target - 6 * excess_tracking_error`, capped by the legal speed mode. The fixed profile anchor avoids cumulative braking. The stronger proportional correction handles tracking errors without depending on the previously reduced speed. Both the executor and rollout model use this rule. Tight corners still use their native speeds; there is no artificial minimum racing speed.

A position-belief shield retains native stopping-distance braking. It also checks measured lateral convergence over the next second, using velocities estimated from positions. The model checks future lane overlap over the same horizon. Collision avoidance therefore comes from both search and the execution shield. Fixed-line validation alone does not establish switch or multi-car safety.

## Measured results

`results.json` stores configurations, native library hashes, completed stints, failures and timing measurements. Prior-version and development controls are labeled separately. Provisional stale-library results from the earlier implementation remain excluded.

All 50 geometries passed three native laps individually. Their fastest flying laps range from 81.503 to 86.167 seconds, with at least 0.309 m pairwise RMS separation around the lap. Lines can share local sections.

| Run | Flying laps, seconds | Finished | Contacts | Clean passes |
| --- | --- | ---: | ---: | ---: |
| Solo MCTS, 352 km/h | 81.514 / 81.514 | 1 | 0 | 0 |
| Two cars, seed 7 | 84.002–84.003 | 2 | 0 | 0 |
| Two cars, seed 19 | 84.001–84.003 | 2 | 0 | 0 |
| Seed 7, synchronized, 4 ms deadline | 84.002–84.003 | 2 | 0 | 0 |
| Seed 19, synchronized, 4 ms deadline | 84.002–84.003 | 2 | 0 | 0 |

The previous solo MCTS control took 86.637–88.577 seconds at 352 km/h. The revised solo driver matches the 81.514-second fixed-reference control and makes no geometry changes. At the previous slowdown location, approximately station 3816 m, the two-car leader now travels about 237 km/h on flying laps. Its slowest tight-corner speeds remain near 87 km/h, as in the qualifying control.

All four two-car races completed six valid car-laps each without contact. The earlier passes that occurred during a severe slowdown did not recur. Restoring pace does not establish successful passing behavior. Simply replacing the recovery anchor without the later safety/search corrections caused contacts or track-limit failures; the archive preserves those failed controls.

Shared arrays occupy 4.02 MB and measured race-process memory remains below 100 MB. Fixed-count search exceeds a 16.7 ms frame budget. Use `--budget-ms 4` for a soft search deadline; the check follows each tree simulation and reference rollout, so it may overshoot by that work. In synchronized seed-7 and seed-19 deadline runs, frame p99/max were 11.47/14.27 ms and 11.41/15.57 ms respectively. These measurements fit a 60 Hz frame budget. Timings exclude rendering, and wall deadlines produce load-dependent policies.

The [500 m report and replay](http://darkmac:1516/cs238-mcts-500.html) contains final measurements and prior-version comparisons. A [deadline-run replay](http://darkmac:1516/cs238-mcts-500-deadline.html) is also available.

## Run

```sh
make mcts-race ARGS='--seed 19 --output Build/online-mcts/my-seed-19'
make mcts-race ARGS='--seed 19 --synchronized --budget-ms 4 --output Build/online-mcts/my-deadline-run'
make mcts-race ARGS='--cars 1 --normal-speed-kmh 352 --boost-speed-kmh 352 --output Build/online-mcts/my-solo'
make python-check
```

Use an empty output directory. Cold runs generate and validate the line bank and calibrate native execution traces; subsequent runs reuse input-hashed caches. `--fixed` disables search for a control run. `--trajectories` permits 4–50 geometries. Iterations, horizon, reward, switch cost and opponent switch hazard support controlled experiments. Use fixed counts to compare seeds and a deadline to assess inference cost.

Each run records configuration, race/trajectory CSVs, all 50 belief probabilities, pass events and decision diagnostics. Race telemetry includes raw profile and effective target speeds, collision/recovery limits, tracking error, blend fraction and control inputs. Decision telemetry includes tree proposals, baseline values, root values/visits and one-step forecast errors. Keep valid completed laps separate from valid completed stints.

Experiments run serially under the existing kernel memory guard, with no job swap and an early stop at 9.8 GB measured machine usage. The guard sampled a 6.51 GB peak in machine memory during this revision. Aggregate additional storage across both experiment worktrees is about 3.74 GB, below 5 GB. Neither 16-car runtime nor rendering performance has been validated.

## Remaining work

The reference fallback restores pace but is conservative. The rollout policy returns to the reference whenever feasible, which may undervalue staying on a passing line long enough to finish an attack. Compare complete passing maneuvers against following the reference with matched hidden-state samples, and validate switch predictions against native steering/yaw transients. Keep retained solo pace and collision-free stints as requirements when evaluating passing frequency.

This branch is stacked on PR #2, which supplies the existing simulator bridge, trajectory generation and qualifying controller. The new policy does not run the previous offline value iteration.
