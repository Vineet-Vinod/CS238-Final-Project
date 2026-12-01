# Discrete trajectory racing

The saved qualifying line still runs **81.51-second flying laps** and reaches
351.9 km/h in the unchanged native simulator. The 100-path policy now also
produces clean overtakes with 320/352 km/h allowances. Across seeds 7, 19 and 41,
the three races recorded 1, 2 and 0 passes. All 18 requested laps were valid and
all six cars finished without contact. This is a first proof of overtaking;
consistent passing and predictable race pace remain unresolved.

## Run

```sh
make python-check
make discrete-benchmark ARGS='--normal-speed-kmh 320 --boost-speed-kmh 352'
make discrete-benchmark ARGS='--seed 19 --normal-speed-kmh 320 --boost-speed-kmh 352'
make discrete-benchmark ARGS='--normal-speed-kmh 320 --boost-speed-kmh 320'
make discrete-benchmark ARGS='--racers 1'
make discrete-report ARGS='Build/discrete-racing/<run>'
make discrete-live ARGS='--normal-speed-kmh 320 --boost-speed-kmh 352'
```

Defaults are 100 trajectories, two cars, three laps and a 300-second limit.
Without explicit caps, both allowances are 400 km/h, above the native speed
profile. Base pace stays at 1.0 and broad leader slowing stays disabled.
The first lap starts from rest; use subsequent flying laps for pace comparisons.

The grid chooses fast trajectories with useful lateral separation, at 7 m
longitudinal intervals. `--start-line 0` starts every car on the qualifying line.
`--grid-lines 1 0` assigns an explicit trajectory to each car. `--fixed` retains
those paths and disables planned switches. `--trajectories`, `--racers`, `--laps`,
`--seconds`, `--seed` and `--output` control the experiment. Outputs require an
empty directory under `Build` so earlier results survive.

A fresh belief of a car within `--boost-distance` ahead grants the higher speed
allowance. Its default is now 160 m. The allowance lasts up to 12 seconds after
the latest qualifying estimate and ends when the pass clears by 12 m. It rises
at 10 m/s per second and falls at 2 m/s per second. This is a target-speed proxy;
engine power and native drag are unchanged. A car can still be limited by its
trajectory or traffic. `--leader-scale` below 1 enables the historical broad pace
reduction. `--no-cooperation` disables the leader's space-making rule for a matched control.
`--free-rollout` omits traffic braking and its terminal correction
from ego forecasts.

The live command uses the existing Python/Unreal bridge and needs the existing
package from `make package`. These results come from headless native physics;
they do not verify a graphical session. `Source/` and `Content/` are unchanged.

## Trajectories and offline values

Trajectory zero preserves the saved controller, line and trained per-node speed
multipliers exactly. Native `Rebuild` supplies every speed profile, including
speed-dependent braking. The reference profile integrates to 79.16 seconds;
the executed flying lap is 81.51 seconds. These are different measurements.

Alternatives use smooth periodic local displacements with flat interiors and
gradual returns to the reference path. Initial candidates cover four sectors at
25%, 75%, 45% and 90% of lap distance with 400 m widths and opposite displacements.
A low-discrepancy sequence fills other positions, widths from 250 to 600 m and
amplitudes from 2 to 5 m. Local changes can preserve a passing lane into a braking
zone instead of changing the whole lap. Every accepted pair is at least 0.30 m
RMS apart. Local sections can still coincide; 100 paths are not 100 physical lanes.

Each candidate must finish a valid three-lap native stint with a pushlap within
110% of the reference. If needed, 2%, 4% or 6% speed corrections apply in changed
curved sections. Unchanged corners and straight sections retain their trained
settings. The accepted bank spans native pushlaps of 81.503 to 86.469 seconds and
profile times of 79.161 to 84.108 seconds. Isolated fixed-path checks do not
validate arbitrary merges or traffic encounters.

Validated arrays are cached under `Build/discrete-racing/banks`, keyed by the
canonical policy, bank code, native library, data and trajectory count. Cold
preparation took 115.6 seconds; warm setup takes about 1.4 seconds. Arrays are
shared across cars. Atomic writes avoid partial cache files.

Offline value iteration solves a trajectory-by-station graph with nine candidate
macro-actions per state. Edges span 16 samples and reward progress minus travel
time and switching cost, discounted by `exp(-edge_seconds / 12)`. Preparation
fails unless the maximum Bellman update reaches 0.01 before the iteration limit.
The current table converges in 48 iterations at residual 0.00814. This is a
single-car table, not a converged multi-agent or belief-space solution.

## Beliefs, racing and control

Runtime state includes trajectory IDs, station, speed, blend progress and an
action commitment timer. Actions choose a target trajectory. A quintic blend
takes at least 60 m and about two seconds of travel. Switches require current
lateral-grip margin, tracking error below 1 m and heading error below 0.08 radians.
The blended path's curvature limits target speed during execution. DRS and
space-making actions retain their selected path for the six-second rollout
horizon; collision braking stays active throughout.

Online planning runs at 5 Hz and evaluates at most 16 candidates over six seconds
in 0.25-second steps. The pool includes both lateral extremes. Offline values
supply the terminal estimate, corrected for predicted blocking during boost.

Each car keeps categorical beliefs over opponents' hidden trajectory IDs and
estimates position, speed, uncertainty and residual lateral motion. Eight
stratified hypotheses approximate intent. Nominal motion along a racing line is
removed before estimating lane-change velocity. Predictions start at observed
lateral pose and follow the believed paths' speed profiles with acceleration
and braking limits. Opponent actions and trajectory IDs are never observed.
These forecasts remain approximate and omit correlations between opponents.

Default observations use direct simulator measurements within 160 m. The safety
controller uses fresh position and speed measurements at 120 Hz; categorical
updates and tactical planning stay at 5 Hz. `--measurement-noise 1 --dropout 0.12`
enables injected sensor stress and disables that direct-measurement shortcut.
Missing measurements increase uncertainty and reaction margins. Stress-case
reliability has not been established for this version.

Both collision risk and following control use a 2.9 m lateral corridor. Following
speed uses integrated stopping distances from the native speed-dependent brake
curve, a body clearance margin and reaction distance. During boost the static
margin is 5.2 m plus two position standard deviations, with 0.05 s reaction for
fresh measurements. Other cars retain an 8 m margin, 0.2 s reaction and 0.7 s
comfort headway. Stale measurements add reaction time. An emergency brake acts
when actual speed exceeds the collision limit. A separate reference tracking
error envelope trims excess deviation without suppressing normal corner cutting.
These are model-based safeguards; native contact checks determine actual safety.

The working overtaking change is cooperative lane selection. A leader with a
fresh trailer 10 to 80 m behind can choose a separate validated path. The rollout
rewards a clear corridor in proportion to the available DRS speed advantage,
while retaining collision cost. Chasers receive the same corridor opportunity
reward. A leader can therefore leave room through a braking zone or corner.
This may cost it time on a slower line, even with base pace 1.0. The observed
passes cannot be attributed to speed caps alone.

When DRS and broad pace adaptation are disabled, switches must improve validated
lap time by at least 0.05 seconds. That avoids unnecessary path changes between
equally fast cars and preserves qualifying pace.

## Results and limits

Three laps per car, 100 paths, base pace 1.0 and no broad leader slowdown:

| Configuration | Flying laps, s | Passes | Finished | Contacts |
| --- | ---: | ---: | ---: | ---: |
| DRS 320/352, seed 7 | 84.02 to 86.31 | 1 | 2/2 | 0 |
| DRS 320/352, seed 19 | 83.74 to 85.17 | 2 | 2/2 | 0 |
| DRS 320/352, seed 41 | 85.32 to 90.93 | 0 | 2/2 | 0 |
| Equal 320/320 control | 84.02 to 84.03 | 0 | 2/2 | 0 |
| Unrestricted solo | 81.514 / 81.514 | 0 | 1/1 | 0 |

The matched solo 320 km/h cap produces 84.022 / 84.030-second flying laps,
**2.512 seconds slower per lap** than the unrestricted reference. Tactical line
choices add their own cost in traffic.

The first pass occurs at 52.075 seconds in seed 7 and 33.883 seconds in seed 19.
All three recorded passes are corner passes under the yaw-rate classifier;
straight passing is not demonstrated by this sample. Seed 19 includes a pass
and counter-pass through the next corner. Seed 41 has no pass and a 90.93-second
outlier, so better pace consistency is still needed. Synchronized decisions collide at 151.842 seconds, retiring both cars after one
valid lap each. The seeds share the same grid and mainly vary decision phasing;
this is not a broad scenario sweep. Pack racing beyond two cars has not been
revalidated after these changes.

A matched seed-7 run with `--no-cooperation` finishes both cars without contact
but has zero passes. Caps alone also produced no clean passes in earlier
full-bank controls. Earlier banks also offered almost no passing width: at reference
speeds above 320 km/h, only 3 of 450 samples had a path more than 2.9 m from the
reference. Wider local paths, consistent clearance rules, longer planning and
fresh collision control help, but allowing the leader to leave room was the
change that produced passes in this experiment. This is not an isolated ablation
of every individual change.

Across the three DRS runs, frame p99 ranges from 4.28 to 7.81 ms and maxima from
4.96 to 10.05 ms. A frame covers two 120 Hz native steps and all active policies;
rendering and file writes are excluded. These measurements fit a 60 Hz frame
budget in the sample, not a worst-case timing guarantee. Peak process RSS is
about 105 MiB and shared model arrays occupy 9.2 MB.

Each run saves config, native results, trajectory validation, telemetry, replay,
`passes.csv` and `summary.json`. A clean pass reverses unwrapped race order with
a 5 m centre gap while both cars remain active. Native contacts retire both cars.
Corner passes use absolute yaw rate above 0.1 rad/s as a proxy. Valid recorded
laps alone do not imply a finished stint; check `all_stints_valid` and `failures`.

Heavy jobs use kernel memory caps, no job swap and a stop at 9.8 GB measured
machine use. CI uses the 1.5 GB native guard. Repository growth stops at 4 GB above
the persistent `Build/discrete-racing/storage-baseline.txt`, below the 5 GB budget.
Do not reset that baseline. See `drs-results.json` for current measurements and
controls. `peak-pace-results.json` and older result files describe previous banks
and policies rather than the current experiment.
