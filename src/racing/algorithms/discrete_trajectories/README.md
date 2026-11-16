# Discrete trajectory experiment

This experiment integrates discrete lap trajectories with the repository's
Python policy API. `Source/` and `Content/` are unchanged. The existing simulator
executes every steering, throttle and brake command, checks track limits, and
retires both cars on contact. The planner approximates future motion; execution
uses the actual vehicle physics.

## Run

From the repository root on Linux:

```sh
make python-check
make discrete-race
make discrete-benchmark ARGS='--trajectories 100 --racers 12 --seconds 180'
make discrete-live ARGS='--racers 6 --seconds 180'
make discrete-sweep
make discrete-report ARGS='Build/discrete-racing/<run>'
```

`discrete-live` uses the existing Python/Unreal bridge and follows the rear car.
It needs an up-to-date package from `make package`, just like the existing
`race-live` command. No simulator rebuild is needed for the algorithm itself.
The same factory works in ordinary `RaceConfig` sessions, including mixed-policy
and human races:

```python
DriverConfig(
    name="discrete",
    algorithm="racing.algorithms.discrete_trajectories:make_driver",
    parameters={"trajectories": 100, "pace": 0.9},
)
```

The CLI accepts `--trajectories 4..256`, `--racers 2..16`, `--seconds 1..600`,
`--seed`, `--output`, `--fixed`, `--synchronized` and `--live`. Outputs must be in
an empty directory under `Build`. The timestamped default avoids overwriting
previous experiments. `--fixed` disables planned switches but retains the same
bank, initial-line selection and following controller. `--synchronized` stresses
all agents' decisions in the same frame. Normal decisions run at 5 Hz with
staggered phases; steering and longitudinal control run at 120 Hz.

The sweep compares 25, 50, 100 and 200 trajectories, a fixed-line baseline, a
second seed and a synchronized 16-car stress case. Set `DISCRETE_SWEEP_OUTPUT`
to choose its parent directory and `DISCRETE_SWEEP_SECONDS` to change the lap-run
time limit. Stress cases intentionally stop after 20 simulated seconds, so their
timeouts are not lap failures or crashes.

`discrete-race` uses the existing 1.5 GB native guard and CPU quota. For latency
measurements, `discrete-benchmark` and `discrete-sweep` use the live-mode resource
guard without that CPU quota. The live guard caps the whole job at 4 GB, reduces
that cap when less machine memory is available, and disables swap. Commands stop
at 9.8 GB measured machine usage. Array-library worker counts are set to one.

The first discrete command saves a persistent repository-size baseline. Subsequent
guarded jobs stop at 4 GB additional repository storage. This leaves room below
the user's 5 GB aggregate limit for the worktree and other generated artifacts. Do not
reset `Build/discrete-racing/storage-baseline.txt` between runs. Generated data,
Python caches and telemetry stay under `Build`; the reference library is in
`Binaries`. No engine assets or simulator source are modified.

## Model

A shared bank contains 100 deterministic lap trajectories derived from the saved
Silverstone line. Low-discrepancy biases and smooth periodic offsets vary the
corner and straight choices. Every pair differs by at least 0.30 m RMS across the
lap samples. Local sections can coincide, so this is not 100 physical lanes.

Speed profiles use curvature, the frozen Silverstone grip/downforce parameters,
longitudinal tuning from the bridge, acceleration and braking constraints. Profile
lap times must be within 30% of one another. These are conservative planned times,
not achieved laps or a claim to match the saved 1:21.503 qualifying driver.
Geometry, speed profiles and the value table are cached and shared across drivers.
Per-driver beliefs and transition state remain independent.

The planner represents its own state by source/destination line, station, speed
and transition progress. A target ID starts a quintic blend over at least 60 m
and approximately two seconds at the current speed. A lateral-grip check rejects
infeasible switches. An active switch finishes before another starts. The existing
racing-line controller follows the blended path; the car's heading, steering,
slip and suspension continue to evolve in the native simulator. This is why speed
and transition phase are needed beyond line ID and station alone.

Each observer maintains a categorical belief over an opponent's trajectory,
station/speed estimates, station variance and observed lateral motion. Only noisy
station, speed and lane measurements within 160 m enter the belief update. Default
dropout is 12%. Opponent line IDs and intended actions are not observed. Predictions
advance between sensor updates; uncertainty grows during missing observations.
An observation likelihood updates the line distribution, and a uniform mixing
prior approximates the possibility of switching. Intent, phase uncertainty and
correlations between opponents are not explicitly enumerated.

Offline discounted value iteration solves a line × station graph with nine
spatial macro-action candidates per state. Edges span 16 samples and reward
progress minus travel time and switching cost. The discount is
`exp(-edge_seconds / 12)`. The maximum absolute Bellman update must fall below
0.01 before the iteration cap; otherwise initialization fails.

Online planning ranks all IDs and rolls out at most 16 promising targets over
three seconds. Eight stratified samples per opponent approximate expected
collision risk. The offline value is the terminal value. A separate belief-based
following rule limits closing speed. This is a factored belief rollout with a
value-iteration terminal table, not an exact belief-space POMDP solution, learned
RL weights, or a converged multi-agent equilibrium. The convergence criterion
applies only to the offline graph. The risk rollout has a fixed horizon.

## Evaluation

Each run saves the race config, native results, per-car telemetry, replay CSV,
trajectory CSV and a summary of solver residual, trajectory separation, profile
times, decision latency, whole-environment frame latency, contacts and passes.
A native frame is two 120 Hz steps. It includes environment observation creation,
all active policies and vehicle stepping; file writes and rendering are outside
the timer. Maximum decision CPU time is recorded separately from wall time.
The native CPU quota can add wall-clock pauses, which is why timing sweeps use
the unthrottled live-mode guard. A measured maximum is not a hard real-time bound.

A clean pass requires a reversal of unwrapped race order with 5 m clearance while
both cars remain active. Corner passes require absolute native yaw rate above
0.1 rad/s at the pass. Contacts come from the environment's oriented-body contact
checks. Finished and retired cars cannot create pass counts or fake contacts.
Gray cars in the HTML replay have finished or retired; red outlines are only
approximate visual footprint checks.

The first full 12-car run completed valid laps without native contact, but did
not produce overtakes. The method therefore establishes small-memory inference
and line switching, not competitive close racing. The following rule and risk
penalty remain conservative. More trajectories alone do not solve that problem.

See `results.json` for measurements from this repository. The standalone report
is generated with `make discrete-report` and opens directly in a browser.

### Recorded laptop results

Twelve cars, seed 7, one lap, default staggered decisions:

| Trajectories | p99 / max frame, ms | Peak RSS, MiB | Finished | Native contacts | Clean passes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 8.93 / 14.92 | 78.7 | 12 | 0 | 0 |
| 50 | 8.26 / 14.55 | 81.4 | 12 | 0 | 0 |
| 100 | 10.49 / 16.69 | 108.5 | 12 | 0 | 0 |
| 200 | 12.05 / 20.10 | 164.1 | 12 | 0 | 0 |

The 100-line table converged in 35 iterations at residual 0.00819. Minimum
pairwise RMS separation was 0.3038 m. Profiles ranged from 117.9 to 129.3 seconds.
The fixed-line baseline finished in 174.25 simulated seconds; the 100-line planner
finished in 161.73 seconds. Both had no contacts or passes. Seed 19 also finished
all 12 cars safely, with no passes. Faster completion is not evidence of better
raceability when the field remains in order.

The 100-line p99 fits a 16.67 ms native frame budget, but its measured maximum
and the second seed's 17.47 ms maximum do not establish a worst-case 60 Hz bound.
The 16-car synchronized stress case reached 33.46 ms. Retain staggered decisions
and reduce the car or trajectory count when more frame-time margin is required.
Rendering and file writes are excluded from these timings.

The live bridge matched the existing package, but the graphical smoke run was
stopped by the currently available memory cap before completing. It remains
unverified. No memory limit was relaxed and no simulator assets were changed.

One model mismatch deserves a follow-up: the rollout forecasts free-space ego
progress, while the execution following rule can brake before that forecast
expects. This can remove the incentive to leave a blocked line. It is a plausible
cause of the observed lack of overtakes, not a tested causal result.
