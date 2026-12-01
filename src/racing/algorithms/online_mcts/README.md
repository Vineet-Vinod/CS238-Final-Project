# Online MCTS racing

This prototype replaces the previous tactical rollout with online belief-tree search. It uses 50 complete racing lines and 320/352 km/h speed modes. It makes a new decision every 0.1 seconds. Simulator code and assets are unchanged.

The prototype can overtake, but does not yet produce frequent competitive racing. One of two tested staggered seeds passed cleanly; a separate seed-19 run with synchronized decisions and a 4 ms search deadline passed in a corner. The other staggered seed and synchronized seed 7 did not pass. All four races completed six valid car-laps each without contact. Search also loses substantial pace through unnecessary line changes.

## Model

The physical state includes station, speed, source and target lines, blend progress, lateral residual and speed mode. The controller also reads its own native position, heading and vehicle state. A line index alone is insufficient to make a physical transition Markovian.

Each opponent has a separate categorical belief over all 50 hidden line IDs. The policy reads only the opponent's identity and current x/y position. Track projection and successive positions estimate its station, speed and lateral motion. A Gaussian lateral-position likelihood uses native calibrated execution traces, with 0.9 m standard deviation and uniform probability diffusion at 0.15 per second. Observations are exact and cover all active cars; this experiment does not add sensor noise or occlusion. The likelihood's noise describes tracking and model error. The beliefs omit correlations and do not explicitly represent an opponent's source/target blend pair.

There are 100 logical actions, `line + 50 * mode`. The 352 km/h mode is legal only when a car is ahead by a positive projected gap divided by own speed of less than two seconds. Execution checks eligibility continuously and drops the higher cap when it expires. It does not force either car to reach its cap.

A geometry change follows a quintic blend over at least 60 m and two seconds of initial-speed travel. Tracking, heading and lateral grip constrain new transitions. While a blend is in progress the car may change speed mode but must finish its current geometry transition. There is no additional tactical hold timer.

## Search

The planner uses POMCP-style root sampling and UCT over action/observation histories, following [Silver and Veness, 2010](https://proceedings.neurips.cc/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf). Each simulation samples hidden opponent line IDs from the current beliefs. Future x/y observations, quantized to 1.5 m cells, branch the tree. Future decisions therefore depend on simulated observations. Python maintains the external categorical filter; this is an approximate POMDP planner, with no convergence claim for the native simulator.

The default is 64 simulations over a six-second horizon. Progressive widening admits approximately `2 * sqrt(visits)` actions. The fastest reference line and current target are considered first when feasible; locally equivalent alternatives are pruned and the remaining order mixes a speed prior with random alternatives. Rollouts prefer the reference line when feasible and otherwise hold the current target. Search chooses the most visited root action. Single-action roots stop after one simulation. The tree is rebuilt each decision and has at most 65 history nodes at the default budget.

Rewards are 0.04 per metre of forward progress, +2 for a completed order reversal with 5 m clearance, -2 for losing that position, -500 for predicted body contact, and `-(0.8 + 0.01 * lateral_change²)` for a line change. The discount time constant is 12 seconds. Reversing order repeatedly carries an equal loss cost. There are no cooperative yielding roles or corridor-clearance rewards.

The generative model uses fixed-line native telemetry for geometry, speed and station rate, plus a longitudinal engine/braking model and grip-limited blends. Opponents are initially anchored to measured motion. After two seconds their future target can change with a 0.15/sec Poisson hazard, with a uniformly sampled candidate and physical feasibility checks. `--opponent-switch-rate` changes this simulation hazard, separately from the filter's fixed diffusion. Opponents are assumed to use their highest eligible speed mode. Their actual MCTS policy and steering/yaw transients are not simulated.

The executor retains the saved qualifying controller. A position-belief following shield uses the native stopping-distance curve; a per-line tracking envelope limits speed during excessive deviation. Thus collision avoidance comes from both search and the execution shield. Fixed-line calibration does not validate multi-car transitions.

## Results

`results.json` archives the verified run summaries and exact experiment options, including native planner hashes. Earlier provisional runs that used a stale native library are excluded. The current wrapper checks the ABI and records the loaded library hash.

All 50 geometries passed three native laps in isolation. Their fastest flying laps range from 81.503 to 86.167 seconds, with at least 0.309 m pairwise RMS separation around the lap. Lines may share a local section.

| Two-car run, three laps each | Finished | Contacts | Clean passes | Flying laps, seconds | Frame p99 / max, ms |
| --- | ---: | ---: | ---: | --- | --- |
| Seed 7 | 2 | 0 | 0 | 88.11–90.80 | 10.85 / 35.31 |
| Seed 19 | 2 | 0 | 1 | 86.49–89.88 | 11.62 / 33.77 |
| Seed 7, synchronized | 2 | 0 | 0 | 87.00–92.39 | 20.66 / 54.05 |
| Seed 19, synchronized, 4 ms deadline | 2 | 0 | 1 | 88.64–91.97 | 9.78 / 12.30 |

The seed-19 pass was on a straight at 241.13 seconds, with 5.28 m longitudinal and 1.97 m lateral separation at the counted event. The deadline run passed in a corner at 256.48 seconds. That classification uses the overtaking car's yaw rate at the completed event. A single load-dependent run does not establish repeatability. A pass requires a reversal of unwrapped race order with at least 5 m clearance while both cars are active. Contacts retire cars and invalidate the pairing. The replay draws the native vehicle footprints to scale.

On the verified seed-7 reward sweep, rewards 8 and 24 also completed cleanly with zero passes; reward 0 caused contact before either car completed a lap. These controls use the preceding build with the same dynamics, before a feasibility-computation performance refactor. Every archived summary retains its own library hash. Changing the reward alone did not reliably improve racing.

Fixed-reference solo flying laps at 352 km/h were 81.514 seconds. The online solo control at the same cap was 86.637 and 88.577 seconds. Fixed-reference laps at 320 km/h were 84.158 seconds. The two-car policy made roughly 100 line changes per race. This is evidence that the planner's transition forecasts and shallow action sampling lose pace even without traffic. Losing the two-second boost window then makes catching up harder.

Shared model arrays occupy 4.02 MB; the native two-car process used about 77 MB peak RSS. Timings include physics, observations and policy execution but exclude rendering. The fixed-count default is reproducible, but the observed worst frames exceed a 16.7 ms budget. `--budget-ms 4` checks a soft wall deadline after each simulation; it can overshoot by one simulation and cannot guarantee frame time under arbitrary system load. In the synchronized two-car deadline run, search p99/max were 4.15/4.48 ms and frame p99/max were 9.78/12.30 ms. This met a 60 Hz frame budget in that recorded run, excluding rendering.

Watch the [corner-pass replay and report](http://darkmac:1516/cs238-mcts.html) or the [fixed-count straight-pass replay](http://darkmac:1516/cs238-mcts-fixed.html).

## Run

From the worktree root:

```sh
make mcts-race ARGS='--seed 19 --output Build/online-mcts/my-seed-19'
make mcts-race ARGS='--seed 19 --synchronized --budget-ms 4 --output Build/online-mcts/my-budget-run'
make mcts-race ARGS='--cars 1 --fixed --normal-speed-kmh 352 --boost-speed-kmh 352 --output Build/online-mcts/my-reference'
make python-check
```

Choose an empty output directory. Cold runs generate and validate the line bank and calibrate its native execution traces; later runs reuse input-hashed caches. `--trajectories` permits 4–50 geometries. `--iterations`, `--horizon`, `--pass-reward`, `--switch-cost` and the opponent switch hazard support controlled experiments. Fixed-count runs are preferable for comparing seeds; wall-clock limits change the policy with machine load.

Each run writes configuration, summary, race and trajectory CSVs, all 50 opponent probabilities per observation, pass events and decision diagnostics. Decision logs include selected/reference/hold values and visits, reference feasibility, tree depth and one-step prediction errors. Keep valid completed laps separate from valid completed stints when reporting failures.

Experiments ran serially under the existing kernel memory guard with no job swap, and an early stop at 9.8 GB measured machine usage. Aggregate new storage across both experiment worktrees is below the user's 5 GB allowance. Neither 16-car runtime nor rendering performance has been validated.

## Next experiment

Improve the transition model before increasing overtake reward again. Calibrate actual line switches, including heading error and steering/yaw response, and compare multi-second predictions with native trajectories. Then use transition-duration actions inside search while keeping the external 10 Hz control interface. This should spend the small simulation budget on meaningful racing decisions. Compare against the fixed reference at identical caps, and require retained solo pace, repeated passes and no contacts across more seeds.

This branch is stacked on PR #2, which supplies the existing simulator bridge, trajectory generation and qualifying controller. The new policy does not run the previous offline value iteration.
