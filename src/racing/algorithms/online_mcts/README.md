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

## Horizon and position-loss study

`--planning-step` changes the spacing of future action choices without changing the immediate action or the 0.1-second execution schedule. The first forecast choice lasts one decision interval. Later choices last the specified multiple of that interval, clipped at the end of the horizon. Physics, contact checks and reward discounting still run at the fine interval inside each choice. This keeps contact checks at their existing resolution. The 12-second reward discount timescale is unchanged. Supported horizons extend to 24 seconds.

For example, `--horizon 12 --planning-step 0.5 --loss-penalty 0.75` uses a twelve-second forecast, half-second future choices and a position-loss cost of 1.5, while keeping the pass bonus at 2. This changes the preference for holding a position; it does not script yielding or reduce the collision penalty. Longer horizons still integrate more physics and can cost more CPU despite their coarser tree.

Run the development comparison with:

```bash
make ai-build mcts-build
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash tools/unreal.sh race \
  uv run --no-sync python -m racing.algorithms.online_mcts.study
```

The study compares baseline, coarse-only, longer/coarse, lower-loss-only and combined configurations on seeds 7, 19 and 41. The additional baseline/horizon/loss/combined check uses seeds 73 and 101, reserved before candidate results. Add `--variants baseline horizon yield combined --seeds 73 101` to reproduce it. Outputs go under `Build/online-mcts/horizon-study`; completed runs resume only when their options match. The study checks total storage across the three experiment worktrees against the existing 462,266,368-byte baseline and reserves 200 MB below the 5 GB limit. Run inside the existing memory guard.

`phases.json` separates alongside, close following and catching time from recorded station gaps while both cars are active. A static corridor audit uses calibrated lane offsets, requiring 2.9 m separation on one side for 100 m and at most 0.5 s extra target-profile travel time. It does not establish transition feasibility or a safe complete pass. Additional decision columns record legal action count, visited lines and compared policies so this screen can be applied to search coverage. These diagnostics do not feed hidden opponent line IDs into the planner.

The 23-run comparison gives the following pass counts. All baseline, horizon, lower-loss and combined races finish six valid car-laps without contact.

| Configuration | Seed 7 | Seed 19 | Seed 41 | Seed 73 | Seed 101 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline: 6 s, 0.1 s choices, loss cost 2 | 1 | 3 | 1 | 2 | 2 |
| Coarse only: 6 s, 0.5 s choices, loss cost 2 | 0, contact/DNF | 1, contact/DNF | 3 | — | — |
| Longer/coarse: 12 s, 0.5 s choices, loss cost 2 | 3 | 0 | 3 | 1 | 2 |
| Lower loss only: 6 s, 0.1 s choices, loss cost 1.5 | 1 | 3 | 1 | 2 | 2 |
| Combined: 12 s, 0.5 s choices, loss cost 1.5 | 4 | 2 | 3 | 1 | 2 |

The combined setting raises the total from 9 to 12 passes. That gain is concentrated in the familiar development seeds, with 9 versus 5 passes; the reserved seeds produce 3 versus 4. The minimum is still one pass. These results do not establish consistent improvement, so the baseline defaults are retained. A pass event before contact remains recorded, but a failed race is not counted as a clean completed stint.

Most race time is spent close behind, rather than catching from a large gap. Baseline seed 7 spends 280 seconds at an 8–40 m longitudinal gap and only 3.3 seconds farther than 40 m. Static passing corridors exist along 48.0% of the reference lap under the 2.9 m/100 m screen. Raising clearance to 3.7 m reduces availability to 37.4%. Under the model's speed-times-curvature split at 0.1 rad/s, availability is 65.5% on straights and 42.2% while turning. Many globally distinct lines share local geometry.

The reserved baseline races expose a search coverage limit. At close-following decisions with multiple choices, an acceptable static corridor is legal 44.2% of the time, visited 12.0% and included in the final policy comparison 6.6%. The mean pool has 30.4 legal lines, 7.5 visited and 3.9 compared. This suggests prioritizing feasible passing candidates within the current budget before adding more trajectories or a larger pass bonus. A static corridor still does not guarantee a safe transition or eventual pass.

Coarser choices also change what the tree can explicitly optimize. The baseline development runs reach at most 1.4 seconds of explicit tree decisions, with continuation rollouts covering the rest of the six-second forecast. The twelve-second runs reach about 5.6–6.1 seconds of explicit choices. This is a search-budget effect, not a convergence result.

Combined frame p99 ranges from 11.0 to 33.0 ms across seeds. Seed 73 includes a 1193 ms wall-frame outlier, while its maximum CPU frame time is 76.2 ms. The records span an interrupted session, and the outlier's cause was not isolated. Fixed-count planning still does not guarantee 60 Hz, and rendering is excluded.

`study_results.json` preserves exact options, phases, failures, search coverage, timings and trace hashes. All three repeated baseline race CSVs match the previous implementation byte for byte. See the [full comparison and replays](http://darkmac:1516/cs238-mcts-horizon-study.html).

Validation: `make python-check` passes mypy, Ruff and all 92 tests. Sampled machine memory peaked at 6.23 GB, and total additional local experiment storage after report generation is 4.73 GB, within the 10 GB / 5 GB limits.

## Passing candidate priority

`--passing-prior` reserves search and comparison slots for up to one passing line on each side of the nearest car ahead. It applies only at the current root, while a line change is feasible and the forward gap is greater than 8 m and at most 120 m. Five samples over the next 100 m must keep the target line at least 2.9 m to the same side of the modeled opponent path. The existing speed/change/lap-time ranking picks the best qualifying line on each side.

The incumbent, reference and current target remain available. Preferred lines enter the root early and take priority within the existing three alternative-policy comparisons. The planner still uses 16 tree simulations, at most 17 nodes and three comparison particles. Preferred actions must beat the incumbent's paired value. This changes allocation within the budget; it does not certify a safe maneuver or change collision safeguards.

Reproduce the candidate comparison with:

```bash
make ai-build mcts-build
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash tools/unreal.sh race \
  uv run --no-sync python -m racing.algorithms.online_mcts.study \
  --variants baseline passing combined combined-passing --seeds 7 19 41 73 101 \
  --output Build/online-mcts/passing-study
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash tools/unreal.sh race \
  uv run --no-sync python -m racing.algorithms.online_mcts.study \
  --variants baseline passing --seeds 233 317 \
  --output Build/online-mcts/passing-study
```

The first five seeds informed earlier work. Seeds 233 and 317 were reserved before priority-trial results. Each configuration pair differs only in `passing_prior`. The experiment logs preferred line IDs and reports whether they were visited, compared and selected. The static corridor audit remains a separate diagnostic using recorded target lines; priority uses the current belief sample and observed lateral residual, without reading hidden simulator intent.

The flag remains disabled by default. In failed priority runs, recent merges received positive rollout scores, then the forecasts became strongly negative after both cars were already committed to blends. More candidate coverage therefore needs to be assessed alongside contacts and clean complete stints.

The 24-race study records these pass events. DNF means both cars retired after contact; preceding passes do not make that race a successful complete stint.

| Configuration | 7 | 19 | 41 | 73 | 101 | 233 | 317 | Clean races |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default, priority off | 1 | 3 | 1 | 2 | 2 | 1 | 2 DNF | 6/7 |
| Default, priority on | 2 DNF | 1 DNF | 4 | 2 DNF | 3 | 3 DNF | 2 | 3/7 |
| Longer/coarse, priority off | 4 | 2 | 3 | 1 | 2 | — | — | 5/5 |
| Longer/coarse, priority on | 4 | 1 | 1 | 2 | 3 | — | — | 5/5 |

Priority raises default-horizon pass events from 12 to 17, but increases contacts from 1 to 4. The clean completed races contain 10 versus 9 pass events, with different completion counts. With the longer/coarser configuration, priority reduces passes from 12 to 11. This is not a reliable improvement in racing, so the flag stays disabled.

Coverage does improve. Among default-horizon close-following choices, a static corridor is legal in 44.2% and compared in 7.2% without priority, versus 45.4% and 44.4% with priority. Thus roughly 16% versus 98% of legal corridor opportunities reach comparison. Race states differ between policies, so these are observed coverage diagnostics. Every preferred line in the logged close-choice cases was included in the final policy comparison.

The failed cases expose a limit in the current maneuver model. In priority seeds 7 and 19, recent merges had positive paired values, followed by predicted collision values near −500 while both cars remained in active blends. The first prediction error could involve intent inference, the opponent's response or transition dynamics; these traces do not isolate one cause. Better checks before commitment and a safe recovery action during a blend are more useful next experiments than another reward increase.

All ten familiar control race CSVs match the previous implementation byte for byte. `make python-check` passes all 96 tests, mypy and Ruff. New tests cover preferred candidate allocation, unchanged legal actions and search budgets, and exact leader-search behavior. The shared model remains 4.02 MB. `passing_results.json` preserves configurations, raw-event distinctions, failures, coverage, trace hashes, timings and resource measurements.

To make room under the shared storage cap, older generated traces were compressed and every file hash verified before expanded copies were removed. Five archives and their per-file manifests remain under `Build/archives` in the older `discrete-racing` and `online-mcts` worktrees. Source, models and simulator assets were retained. The native memory guard remains active, and the study storage guard includes the five current algorithm experiment worktrees.

See the [passing-priority comparison and replays](http://darkmac:1516/cs238-mcts-passing-prior.html). Contact replays include the exact final native poses when retirement occurred between CSV samples and pause at the final frame.

For this study, sampled native-run machine memory peaked at 5.83 GB. Additional local storage across the five experiment worktrees after report generation is 4.73 GB. Both remain within the 10 GB / 5 GB limits.

## Ten-car standing-grid evaluation

The runner supports `--grid staggered`: two columns at centreline offsets +3 m and −3 m, with 8 m longitudinal spacing between consecutive grid positions and 16 m between cars in the same column. Cars start stationary, assigned to the configured initial trajectory. The initial poses are checked on track and without body overlaps. The existing controller takes them from their grid offsets onto their racing lines.

The ten-lap evaluation uses the longer-horizon configuration without candidate priority:

```bash
make ai-build mcts-build
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash tools/unreal.sh race \
  uv run --no-sync task mcts --cars 10 --laps 10 --seconds 1500 --seed 7 \
  --grid staggered --compress-logs --belief-log-seconds 1 \
  --horizon 12 --planning-step 0.5 --loss-penalty 0.75 \
  --output Build/online-mcts/ten-car-grid
```

The planner and native physics binaries are the same as in the previous study. Decisions and belief updates still run every 0.1 seconds, with 50 trajectories, up to 16 simulations and three policy comparisons. Saved belief vectors are sampled at 1 Hz; decision logs retain every decision and replay trajectories retain the existing 15 Hz samples. CSV telemetry streams directly into gzip files. A progress JSON updates every simulated second, and combined experiment storage is checked every ten simulated seconds.

Race progress includes each grid slot's starting station when detecting overtakes, rather than assuming a seven-metre single-file grid. A pass still requires 5 m race-order clearance between active cars. Lap, finish and retirement incidents retain exact simulator timestamps and poses. Frame timings cover two native physics steps with observations and scheduled planning; telemetry and rendering are excluded.

Each surviving car runs ten native-validated laps. Contact retirement and invalid-lap checks remain enabled. Failed and finished cars are removed from further interactions. This is an F1-style grid layout, not a simulation of safety cars, debris or a race-wide chequered flag for lapped cars. Classification uses elapsed time from the common start, because cars behind the start line begin their native lap clocks at their first crossing.

Seed 7 completed in 973.667 simulated seconds. Four cars finished and six retired in three contacts. Car 1 won in 972.692 s; the four finishers were within 0.975 s. Fourteen passes were recorded, or 1.4 per race lap and 0.20 per completed car-lap. All 70 completed car-laps were valid. Seven passes were exchanges between cars 2 and 3; both retired on lap ten. The winner made no on-track passes and inherited the lead after those retirements.

| Position | Car | Laps | Status | Elapsed, s |
| --- | --- | ---: | --- | ---: |
| 1 | car-1 | 10 | Finished | 972.692 |
| 2 | car-4 | 10 | Finished | 973.025 |
| 3 | car-9 | 10 | Finished | 973.342 |
| 4 | car-10 | 10 | Finished | 973.667 |
| — | car-2, car-3 | 9 each | Contact on lap 10 | 909.425 |
| — | car-5, car-8 | 4 each | Contact on lap 5 | 427.508 |
| — | car-6, car-7 | 2 each | Contact on lap 3 | 286.983 |

Native frame p99/max were 106.85/142.00 ms, with a 141.07 ms maximum CPU frame. Individual decision p99/max were 49.03/107.69 ms. The run took about 25.7 wall minutes, averaging 0.63 simulated seconds per wall second. Synchronous simulated decisions therefore do not establish real-time control on this laptop. Computation and maneuver reliability are the constraints exposed here; process peak RSS was only 105.3 MB, and shared model storage remains 4.02 MB.

`make python-check` passes all 97 tests, mypy and Ruff. The grid regression verifies all ten native starting poses are stationary, on track and without overlaps. Planner and physics binaries match the preceding experiment. Exact configuration, classification, incidents, lap/pass counts, timelines and artifact hashes are in `ten_car_results.json`.

The [full ten-car report and replay](http://darkmac:1516/cs238-mcts-ten-car-grid.html) includes the standing start, a race-position chart and replay jumps to passes and retirements. This one race is not sufficient to estimate general reliability. The observed contacts and frame cost prevent a claim of safe, real-time ten-car racing.

Sampled machine memory peaked at 7.76 GB, and additional local experiment storage after the report is 4.60 GB, within the 10 GB / 5 GB limits. Earlier horizon/priority study traces were compressed and file hashes verified before expanded copies were removed; those archives and manifests remain available in their original worktrees.

## CPU performance experiments

Exact x/y projections use a bounded cache shared by the cars' immutable trajectory bank. Segment lengths are computed once, and the controller reuses duplicate trajectory samples. These changes retain the original geometry calculations and floating-point expression order.

`--workers N` enables a persistent thread pool for independent native searches. Belief updates and steering remain on the main thread. All controls use the same pre-step observations, and physics waits for every scheduled search. A driver owns its own planner and random stream; the model arrays are read-only and shared. The default remains one worker.

The normal eight-phase decision schedule usually makes only one or two cars due in a physics step. A larger pool cannot create additional simultaneous work. The existing `--synchronized` option allows all cars to plan together every 0.1 seconds, which trades fewer opportunities to spread work across frames for more concurrency. It changes decision phases and requires its own racing evaluation.

Run the fixed-budget, ten-car throughput comparison with:

```bash
make ai-build mcts-build
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash tools/unreal.sh race \
  .venv/bin/python -m racing.algorithms.online_mcts.benchmark \
  --workers 2 --output Build/online-mcts/benchmark-2
```

Repeat with workers 1, 4 and 8, using a new output directory each time. Add `--synchronized` only for a separate matched comparison. The benchmark simulates 60 seconds, excludes the first ten seconds from frame percentiles, and hashes every native state, action and line/profile assignment at 120 Hz. Whole-run wall time includes trace hashing; frame timings exclude hashing, telemetry and rendering. The settings match the previous ten-car race: seed 7, staggered grid, 12-second horizon, 0.5-second tail choices, 16 simulations and loss multiplier 0.75.

Fixed-count trace equality does not apply to time-limited search: changing available wall time can change the number of simulations. No GPU kernels or simulator changes are included.

The measured 60-second, ten-car controls have these timings:

| Schedule and implementation | Wall, s | Frame p99, ms |
| --- | ---: | ---: |
| Original serial | 162.15 | 111.08 |
| Final serial control | 127.78 | 98.44 |
| Native search threads, 4 | 119.83 | 98.50 |

Native threading adds about 6% throughput over cached serial execution under the normal decision schedule. Most of the total 26% runtime reduction comes from reuse. Frame p99 is unchanged by threading, and observed maxima vary. The rejected whole-driver thread variant took 127.77 seconds and produced a 284 ms maximum frame.

Synchronized decisions have their own matched controls:

| Workers | Wall, s | Frame p99, ms | CPU / wall |
| --- | ---: | ---: | ---: |
| 1 | 124.01 | 332.22 | 1.00 |
| 4 | 71.89 | 152.08 | 2.61 |
| 8 | 66.89 | 134.54 | 3.35 |
| 10 | 69.64 | 136.32 | 3.34 |

Eight workers gave the best synchronized throughput, about 1.85 times the synchronized serial control. Ten workers added no benefit. Even the fastest run took longer than simulated time, and its 135 ms p99 frame cost remains above the 16.7 ms budget for 60 Hz before rendering. The default remains serial with staggered decisions; threaded and synchronized modes are explicit options.

Every staggered run matches the original native-state/action/line trace exactly at 120 Hz, including the first two passes. All synchronized traces match their own serial control exactly. They differ from the staggered control because decision phases changed. These short timing trials do not replace a ten-lap reliability evaluation.

`make python-check` passes mypy, Ruff and all 100 tests. Sampled total machine memory peaked at 6.59 GB; process RSS remained below 99 MB. Additional experiment storage is 4.762 GB. Both limits remain satisfied.

[`performance_results.json`](performance_results.json) preserves timings, protocol, resource measurements and trace/library hashes. See the [CPU performance report](http://darkmac:1516/cs238-mcts-performance.html).


## Drive against one AI

The human-race launcher starts one human car and one MCTS opponent, seven metres behind. Both cars wait for at least 10% human throttle before physics starts. Press P to pause and Esc to exit. Startup waiting and pauses are excluded from live update interval statistics. The AI uses a 4 ms soft search budget to leave time for presentation; complete search panels can exceed that deadline.

The default AI target cap is 352 km/h in both speed modes, with no blanket corner-speed penalty. Solo calibration produced 86.20 s clean flying laps at 300 km/h, 84.00 s at 320 and 89.19 s at 280. First laps from a standing start are slower. Equal caps keep the speed cap independent of boost eligibility.

Run from the worktree with a compatible existing Unreal package at `Binaries/Package`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash tools/unreal.sh race \
  .venv/bin/python -m racing.algorithms.online_mcts.human
```

Change `--cap-kmh` for another pace, `--budget-ms` for another soft planning budget, and `--laps` for stint length. Each invocation chooses a new output directory under `Build/online-mcts`. The packaged simulator and its assets are unchanged.

A three-lap headless proxy at roughly 85 s pace and the 300 km/h AI both finished with valid laps and no contact. The AI retained 86.20 s flying laps with its 4 ms budget. Simulation compute p99/max was 5.44/6.19 ms per four physics steps, corresponding to the 30 Hz live state-update interval. This excludes Unreal and human input and does not establish live smoothness or safety against human driving.

Sessions save `timings.csv` with simulation time, wall time, compute time and live update intervals, plus summary quantiles in `resources.json`. Vehicle telemetry and lap results use the existing session files. A 30 Hz state exchange is separate from Unreal rendering FPS. Long intervals can cause input and vehicle-motion lag even when the viewer keeps rendering.

The launcher checks combined experiment storage once per second and stops at 4.8 GB, preserving headroom below the 5 GB limit. Run it inside the existing memory guard. [`human_results.json`](human_results.json) preserves the solo and proxy configurations and results; the first human drive is reported below.


The first live human drive retired both cars after contact at 164.292 s on lap two. The AI completed one valid 92.09 s standing-start lap; the human completed one invalid 94.06 s lap. No car completed the stint. Before contact, the human drew alongside and braked while the AI path converged laterally. The final CSV sample, 0.017 s before retirement, places the AI 3.87 m ahead along the track, with 2.29 m lane separation. That sample is not the exact contact pose.

Live compute p99/max was 8.94/12.07 ms per 30 Hz update. Actual update-interval p99/max was 47.68/68.82 ms, with 23 intervals above 50 ms out of 4928. This separates modest solver cost from update jitter; Unreal rendering FPS was not measured.

The immediate execution shield skips opponents beside or behind, so it does not enforce side-by-side corner room. The current live telemetry does not retain trajectory IDs or search decisions, and cannot determine whether the convergence was a new line switch or continued tracking. A future safety change needs to cover both cases, with decision logging to diagnose the chosen path. The first human race therefore establishes a working live setup and exposes a clearance failure, rather than demonstrating safe racing.

See the [human-race calibration and first-drive report](http://darkmac:1516/cs238-human-ai-ready.html).


## Side-by-side corner clearance

The executor reserves a temporary lateral corridor when observed positions put another car alongside or predict overlap within one second. It uses physical separation in the ego body frame to avoid treating diagonal single-file cars as side-by-side. A reservation retains its side until the overlap clears and then fades over one second. Cars ahead and behind are both covered.

Steering lookahead points are constrained to leave three metres of lateral room within the existing track bounds. A smooth join limits target discontinuities, and the controller applies its grip-based speed limit to the corrected path. If the corridor cannot fit, the car holds its current lane and the trailing car yields; a consistent side rule resolves near-level ties. New line switches are disabled while the reservation is active.

The planner retains 50 discrete lines and its existing search budget. This is an execution shield, with temporary continuous steering-target correction. Native rollout geometry remains nominal, so forecasts during a constrained maneuver are approximate. The shield does not establish collision-free racing against arbitrary human maneuvers.

The recorded corner replay uses native AI dynamics and interpolated human positions. The unguarded reference path contacts at about 164.33 s, close to the recorded 164.29 s event. The guarded replay avoids contact. Across nine time/heading variations, the control contacts in two and the guard in none; all guarded native trajectories remain on track. Human body heading is inferred, and the two seconds after the recorded endpoint use a synthetic lane-holding braking continuation.

Three-lap two-AI validation retains racing:

| Seed | Control passes | Guarded passes | Guarded contacts | Finished |
| --- | ---: | ---: | ---: | ---: |
| 7 | 4 | 6 | 0 | 2/2 |
| 19 | 2 | 4 | 0 | 2/2 |
| 41 | Not rerun | 9 | 0 | 2/2 |

All eighteen guarded car-laps were valid, with no stalls. These runs use the previous 12-second/coarse planner and the original 320/352 km/h modes with the 30 km/h normal-profile penalty. The separate human-pace proxy uses equal 300 km/h caps and no penalty; it retains 86.20 s flying laps, with 5.46/5.91 ms compute p99/max per 30 Hz update. Free-air regression traces are unchanged by the guard.

Human sessions now save AI-decisions.csv with selected and actual line IDs, active reservations and target corrections. Compressed states.bin.gz stores the existing native bridge packets at 30 Hz and at exact retirement/finish transitions, including the final poses. This supports subsequent diagnosis without guessing the path or body heading.

make python-check passes mypy, Ruff and all 114 tests. Source simulator code, assets and native library hashes are unchanged. clearance_results.json preserves the controls, replay variations, configurations and resource measurements. See the [clearance-fix report](http://darkmac:1516/cs238-side-clearance.html). A new human drive is still needed to assess the corrected behavior interactively.

## Live frame pacing

Live sessions now cap Unreal rendering at 30 FPS, matching the existing 30 Hz state exchange. Physics remains at 120 Hz. The resolution stays at 1600 by 900, with the same graphics settings and AI policy. Sends use an absolute deadline before socket transmission, so controller and recording work consume the interval before the next send. A stall longer than one frame resets the deadline rather than producing a catch-up burst.

Two 60-second controls and a 90-second repeat used an automated 310 km/h proxy against the usual 300 km/h MCTS opponent. Recording and the resource guards were enabled. The first ten simulated seconds are excluded below. These are intervals between received viewer replies, not display scanout or human input latency.

| Configuration | Samples | Reply interval p99, ms | Maximum, ms | Above 50 ms |
| --- | ---: | ---: | ---: | ---: |
| Original pacing, 60 FPS, control 1 | 1500 | 57.92 | 69.07 | 112 |
| Original pacing, 60 FPS, control 2 | 1500 | 62.29 | 76.36 | 131 |
| Send pacing, 60 FPS | 1500 | 61.19 | 69.46 | 152 |
| Send pacing, 30 FPS | 1500 | 33.70 | 33.96 | 0 |
| Send pacing, 30 FPS, 90-second repeat | 2400 | 34.07 | 53.94 | 1 |

Changing send pacing alone did not improve the tails. Separate Unreal CSV captures found average GPU work of 21.74 ms at the 60 FPS cap, above the 16.67 ms frame budget. At the 30 FPS cap, measured frame time averaged 33.34 ms with a 34.95 ms p99. This supports rendering pressure and asynchronous exchange timing as causes of the observed jitter. It does not explain every possible hitch.

The repeat's compute p99/max was 9.71/12.14 ms per four physics steps. Controller p99 was 8.21 ms, native physics 2.10 ms, and recording 1.00 ms. Python GC stayed below 0.63 ms. The original human race's isolated 128 ms interval did not reproduce. Both controls and both retained candidate runs reached the same 298.91 km/h AI peak. The AI cap and soft planning budget remain unchanged.

`timings.csv` now splits observation construction, controller work, native physics, lap/contact bookkeeping, recording, telemetry, packet encoding, socket send/receive, pacing, deadline lateness and Python GC. Compute and recording also record main-thread CPU time. GC overlaps those stages; it must not be added to their total. `timing_write_previous_ms` belongs to the preceding row. `send_interval_ms` and `reply_interval_ms` measure the actual exchange cadence; the older `live_update_interval_ms` includes pacing after a reply in the original mode. Summary quantiles and rendering configuration are saved in `resources.json`.

`RaceConfig.live_pacing="reply"` and `render_fps=60` reproduce the original configuration. Defaults are `"send"` and `30`. Set `unreal_csv_frames` to a positive frame count to capture built-in engine timings under `Build/Saved/Profiling/CSV`. Engine profiling carries overhead and was disabled in the retained comparisons.

[`pacing_results.json`](pacing_results.json) preserves complete configurations, timing quantiles and artifact hashes, including the rejected viewer-alignment variant and separate engine captures. The configurations can be rerun through `run_recorded` after updating their output, data and line paths to the current worktree. Keep the storage-monitor thread and run inside `tools/unreal.sh race`, with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, as the human launcher does.

These short, single-seed proxy tests support the 30 FPS default. Another human drive is needed to assess steering feel. See the [live pacing report](http://darkmac:1516/cs238-live-pacing.html).

`make python-check` passes mypy, Ruff and all 117 tests. Sampled machine memory peaked at 7.31 GB, and added experiment storage was 4.553 GB after validation. Both limits remain satisfied.

## Faster human opponent

The human-race launcher now defaults to a 352 km/h cap in both speed modes. A new solo run completed three valid laps without contact: 86.831 s from a standing start, then 81.503 and 81.514 s. The 4 ms soft planning budget and 30 FPS viewer settings are retained. Use `--cap-kmh 300` to reproduce the previous calibration, or `--cap-kmh 320` for an intermediate pace.

The latest completed human race explains why 300 was insufficient. The human's valid flying lap was 85.135 s against the AI's 86.212 s. The human peaked at 352.22 km/h and the AI at 298.91. Both finished with no contacts. The human's first two laps were invalid. Viewer-reply interval p99 was 33.78 ms after the first ten simulated seconds.

The cap change is a faster-opponent test, with no claim that it resolves passing. Matched three-lap races against an 85.00 s proxy produced no completed passes at any of 300, 320 or 352 km/h, across seeds 7, 19 and 41. The proxy starts seven metres ahead, follows line zero without planning and has a 310 km/h cap. A completed pass requires a change in race order with five metres of clearance. All 54 car-laps were valid, and every car finished without contact. At the higher caps the AI caught the proxy and lost its pace advantage in traffic.

A separate 100-second diagnostic compared a 4 ms budget, an 8 ms budget, passing-candidate priority, and unlimited search with priority. None passed. At 4 ms, all 355 decisions with comparison samples completed three comparisons; 645 decisions performed none. Removing the deadline therefore did not remove the observed blockage in this diagnostic. The live budget remains 4 ms.

The rollout model applies the ego speed settings and trajectory profiles to every car. Consequently, a slower opponent is predicted to regain the same target performance. Estimating opponent pace may improve forecasts, but these trials do not establish it as the cause of the passing failure. An adaptive ego pace target should also be used by both native rollouts and the executor. Changing only executed throttle would leave the planner forecasting a different car.

[`human_pace_results.json`](human_pace_results.json) preserves the human observation, matched controls, solo calibration, budget diagnostics, configurations and artifact hashes. The proxy does not reproduce a human's straight/corner speed distribution or response to an attack. The next human drive should test the faster cap before adding adaptive pace control.

`make python-check` passes mypy, Ruff and all 117 tests. Sampled machine memory during this study peaked at 5.86 GB, and additional experiment storage was 4.702 GB after validation. Simulator source, assets and native library hashes are unchanged.


## Human-race following diagnosis

The subsequent 352 km/h human drive still behaved as a following controller. The human completed 92.691, 85.870 and 89.593 second laps, all invalid. The AI completed three valid laps in 91.511, 85.869 and 87.242 seconds. Both finished without contact. The user reports yielding near the end. The median recorded gap between 10 and 240 seconds was 34.97 m, including repeated 20–30 m plateaus and larger excursions.

A native-physics replay of the recorded human motion reproduced the AI finish at 266.258 seconds versus the actual 266.158 seconds. The AI observes opponent positions; recorded heading and elevation are used for contact validation. Human poses are interpolated from 30 Hz snapshots. Counterfactual human motion is fixed and cannot respond to the AI, so this is a diagnostic rather than interactive validation.

| Variant | First AI pass, s | Seconds within 20 m before 240 s | Outcome |
| --- | ---: | ---: | --- |
| Original control | 256.73 | 19.07 | Three clean laps |
| 0.1 s reaction allowance | 261.23 | 43.57 | Three clean laps |
| Online scalar opponent pace | 256.38 | 15.50 | Three clean laps |
| 256 iterations, 16 ms budget, 12 s horizon | 257.44 | 19.93 | Three clean laps |
| Fixed optimal line without MCTS | 257.38 | 30.80 | Three clean laps |
| Commit to the passing corridor | None | 18.33 | Two laps at recording end |

None established a pass before the final section where the user yielded. The smaller reaction allowance gets the AI closer, but did not improve overtaking. Separate tests of shorter horizons, overtake rewards of 20 and 100, alternative shield forecasts, scalar and track-local opponent pace, persistent sampled intent and three straight-biased trajectory replacements also failed to resolve this recording. One pace/persistence combination went off track; an inconsistent merge-veto prototype was also rejected. All negative and failed cases remain available.

The original bank has at least one 2.9 m passing corridor over 100 m at 49.3% of track stations, over 200 m at 34.9%, over 400 m at 18.2% and over 600 m at 8.2%. This geometry coverage does not establish dynamically feasible passes. Three additional straight-biased lines validated at 82.13, 83.10 and 84.92 seconds, but did not extend corridor coverage or solve the replay.

No race-policy change was accepted from this study. A target-performance fraction could slow the AI after it leads; the chasing default already requests full available pace. The next structural experiment should express a complete passing manoeuvre with a lateral path, speed schedule and merge, and check its transitions against native physics. The current line bank can remain a reference set. These trials do not isolate one sufficient fix.

[`following_results.json`](following_results.json) preserves the actual race, replay outcomes, synthetic controls, artifact hashes, method and limitations. The [full following study](http://darkmac:1516/cs238-human-following.html) also includes the replay script. Experimental native patches and binaries remain under `Build/online-mcts`; production native hashes and simulator assets are unchanged.

`make python-check` passes mypy, Ruff and all 117 tests. Sampled machine memory peaked at 5.56 GB, and added experiment storage after clearing generated CI caches was 4.707 GB. Both resource limits remain satisfied.
