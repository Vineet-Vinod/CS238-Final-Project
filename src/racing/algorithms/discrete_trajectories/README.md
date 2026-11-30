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
make discrete-benchmark ARGS='--seed 19 --output Build/discrete-racing/my-overtaking-run'
make discrete-live ARGS='--racers 2 --seconds 300'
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
    parameters={"trajectories": 100, "normal_speed_kmh": 280, "boost_speed_kmh": 310},
)
```

The default is the 280/310 km/h experiment: 100 trajectories, two cars, equal
base pace of 1.0 and a 300-second limit for one lap. Broad leader slowing is
disabled. This smaller penalty has not reproduced the earlier overtaking proof.

The CLI accepts `--trajectories 4..256`, `--racers 2..16`, `--seconds 1..600`,
`--seed`, `--output`, `--fixed`, `--synchronized`, `--leader-scale 0.4..1`,
`--normal-speed-kmh 100..400`, `--boost-speed-kmh 100..400`,
`--boost-distance 10..160`, `--free-rollout` and `--live`. Boost speed must be
at least the normal speed. Outputs must be in
an empty directory under `Build`. The timestamped default avoids overwriting
previous experiments. `--fixed` disables planned switches but retains the same
bank, initial-line selection, speed caps and following controller.
`--boost-speed-kmh 280` gives the equal-280 control; `--normal-speed-kmh 310`
gives the equal-310 control. `--leader-scale 1` is the default and disables the
previous broad adaptive slowing. `--free-rollout` removes traffic
braking from the ego forecast while keeping execution braking enabled. These
controls are independent. `--synchronized` stresses
all agents' decisions in the same frame. Normal decisions run at 5 Hz with
staggered phases; steering and longitudinal control run at 120 Hz.

The sweep compares 25, 50, 100 and 200 trajectories on 12-car grids, a fixed-line
baseline, a second seed and a synchronized 16-car stress case. It retains the
original grid sizes for latency comparisons.
Set `DISCRETE_SWEEP_OUTPUT`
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
collision risk. Ego station and speed advance in 0.25-second steps with acceleration
and braking limits. The same belief-based traffic speed limit constrains both the
forecast and execution. This removes the previous assumption that a blocked car
can keep making free-space progress. A small hold-line bonus discourages needless
switches without outweighing a useful passing line. Opponent forecasts still
assume constant longitudinal speed. The offline value is the terminal value.
This is a factored belief rollout with a
value-iteration terminal table, not an exact belief-space POMDP solution, learned
RL weights, or a converged multi-agent equilibrium. The convergence criterion
applies only to the offline graph. The risk rollout has a fixed horizon.

The current speed-cap experiment gives all cars the same base pace. Normally the
target is `min(profile_speed, 280 km/h)`. A fresh belief that an opponent is ahead
within 80 m grants a 310 km/h allowance, still bounded by the trajectory profile
and following controller. Eligibility remains for 12 seconds after the most recent
qualifying estimate, so it can carry onto a straight. It ends earlier when a fresh
estimate confirms that the pass is clear by 12 m. The cap rises at up to 10 m/s per
second and falls at up to 2 m/s per second. These are target-speed ceilings;
native acceleration, drag and braking determine actual speed. Targets below
280 km/h are unchanged. The capped target is used in both execution and ego
rollouts. No energy store, drag reduction or engine-power increase is simulated.

The previous adaptive-pacing experiment deliberately created passing opportunities.
It is disabled by default; `leader_scale` below 1 enables it. A car with no observed
opponent in the next 90 m yields to the nearest challenger 18 to 80 m behind,
provided its speed is above 12 m/s. Only belief estimates less than one second old
can trigger this. Its target pace falls to 55% of its configured base pace, with
a maximum decrease of 0.10 pace units per second. It yields until the challenger
is 12 m ahead, the estimate goes stale, or 18 seconds elapse. Pace then recovers
at 0.08 units per second, with a 10-second cooldown. The 18 m rear threshold keeps
a newly leading car from yielding while the previous pass is still clearing.
This is a hand-designed pace controller, not a policy learned by value iteration.

## Evaluation

Each run saves the race config, native results, per-car telemetry, replay CSV,
trajectory CSV and a summary of solver residual, trajectory separation, profile
times, decision latency, whole-environment frame latency, contacts and passes.
`passes.csv` records the time, car names, station, race-order gap and lateral gap
of each counted pass. The replay records pace and yielding state, and its pass
buttons jump to three seconds before each event.
A native frame is two 120 Hz steps. It includes environment observation creation,
all active policies and vehicle stepping; file writes and rendering are outside
the timer. Maximum decision CPU time is recorded separately from wall time.
The native CPU quota can add wall-clock pauses, which is why timing sweeps use
the unthrottled live-mode guard. A measured maximum is not a hard real-time bound.

A clean pass requires a reversal of unwrapped race order with a 5 m centre gap while
both cars remain active. Corner passes require absolute native yaw rate above
0.1 rad/s at the pass. Contacts come from the environment's oriented-body contact
checks. Finished and retired cars cannot create pass counts or fake contacts.
Gray cars in the HTML replay have finished or retired; red outlines are only
approximate visual footprint checks.

The original full 12-car runs completed valid laps without native contact but
produced no overtakes. The subsequent broad adaptive slowing produced clean
passes in a two-car proof. The current 280/310 caps trade that large slowdown for
a much smaller performance penalty, but have not produced two-car passes.

See `results.json` for the original measurements, `overtaking-results.json`
for the historical broad-slowdown proof, and `speed-cap-results.json` for the
current experiment and matched controls. The standalone report
is generated with `make discrete-report` and opens directly in a browser.

### Original laptop results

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

### Historical adaptive overtaking proof

The proof uses the unchanged simulator with contact retirement and invalid-lap
retirement enabled. See `overtaking-results.json` for measured outcomes, including
failed controls and the six-car test. These runs used commit `89bc756`, before
the 280/310 caps and equal base pace replaced the defaults.

| Configuration | Seed | Passes / corner passes | Finished | Contacts | p99 / max frame, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive, 2 cars | 7 | 3 / 3 | 2 | 0 | 1.78 / 2.36 |
| Adaptive, 2 cars | 19 | 3 / 2 | 2 | 0 | 1.86 / 3.72 |
| Adaptive, 2 cars | 41 | 5 / 2 | 2 | 0 | 3.05 / 4.52 |
| Fixed lines, adaptive pace | 7 | 0 / 0 | 2 | 0 | 0.54 / 1.45 |
| Switching, adaptive pace disabled | 7 | 0 / 0 | 0 | 1 | 1.88 / 2.12 |
| Switching, free-space ego forecast | 7 | 5 / 3 | 2 | 0 | 1.42 / 1.69 |
| Adaptive, 6 cars | 7 | 4 / 3 | 2 | 2 | 6.11 / 9.51 |

The default race first counts a pass at 8.125 s, then at 18.042 s and 24.483 s.
Both cars finish valid laps by 162.725 s. Across the three two-car seeds, peak
process RSS is about 107 MiB; the shared model still uses 9.2 MB. These are headless
native timings, with file writes and rendering excluded.

The controls show that fixed lines do not pass just because the leader slows.
They do not show that traffic-aware rollout is necessary for passing: the
free-space forecast also passes on this seed. Adaptive pacing, following control,
rollout integration and a smaller hold-line bonus changed together from the
original algorithm, so their individual effects are not isolated. The no-yield
control collides, and the six-car case retires four cars. Three clean two-car seeds
are a first proof, not a safety guarantee. The next problem is safe merging in
traffic, before raising the default car count.

### Current 280/310 km/h experiment

Every car now has base pace 1.0; there is no broad leader slowdown. These paired
runs keep trajectories, starting grid, observations and planning settings fixed.
The equal-310 control changes only the normal cap to 310, and the equal-280
control changes only the boost cap to 280.

| Configuration | Seed | Passes | Finished | Contacts | Leader lap, s | Chaser maximum, km/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 280/310 | 7 | 0 | 2 | 0 | 122.870 | 285.43 |
| 280/310 | 19 | 0 | 2 | 0 | 122.898 | 285.40 |
| 280/310 | 41 | 0 | 2 | 0 | 122.897 | 285.43 |
| Equal 280 | 7 | 0 | 2 | 0 | 122.870 | 278.90 |
| Equal 310 | 7 | 0 | 2 | 0 | 122.766 | 288.99 |
| Equal 310 | 19 | 0 | 2 | 0 | 122.703 | 306.33 |
| Equal 310 | 41 | 0 | 2 | 0 | 122.756 | 306.68 |
| 280/310, 6 cars | 7 | 0 | 6 | 0 | 122.870 | 306.91 |

All recorded laps were valid. Across the three paired seeds, the normal cap costs
the leader 0.103 to 0.195 seconds per lap, about 0.08% to 0.16%. The default race
finishes in 125.675 seconds. This comparison isolates the cap change; comparisons
against the historical 55% slowdown also change base pace and are not an estimate
of the cap's individual effect.

Simple proximity eligibility ended before the fastest sections. Holding it for
12 seconds raised two-car chasing speeds from roughly 279 to 285 km/h, but did
not produce a pass. The six-car run reached about 307 km/h at the back of the
field and still had no passes. The target allowance is therefore implemented,
but line choice, traffic braking and the short planning horizon still need study.
The experiment does not establish which of those is preventing overtakes.

The shared model remains 9.2 MB and peak process RSS stays around 108 MiB. The
six-car run measured 7.51 ms p99 and 9.54 ms maximum per headless native frame.
Rendering and file writes remain excluded. The current regression race checks
valid completed laps and no contacts; it does not assert an overtake that these
speed caps have not produced.

```sh
make discrete-benchmark ARGS='--normal-speed-kmh 280 --boost-speed-kmh 310'
make discrete-benchmark ARGS='--boost-speed-kmh 280'
make discrete-benchmark ARGS='--normal-speed-kmh 310'
```
