# Discrete trajectory racing

The current experiment restores the saved qualifying driver's speed plan. The
reference trajectory runs valid flying laps around **81.51 seconds**, with actual
speeds around **351.9 km/h**, in the unchanged native simulator. The earlier
118-second profile was an overly conservative replacement and is no longer used.

## Run

From the repository root:

```sh
make python-check
make discrete-race
make discrete-benchmark ARGS='--racers 1 --laps 3'
make discrete-benchmark ARGS='--seed 19 --racers 2 --laps 3'
make discrete-benchmark ARGS='--racers 1 --normal-speed-kmh 280 --boost-speed-kmh 310'
make discrete-benchmark ARGS='--racers 1 --normal-speed-kmh 310 --boost-speed-kmh 310'
make discrete-report ARGS='Build/discrete-racing/<run>'
make discrete-live ARGS='--racers 2 --laps 3'
```

Defaults are 100 trajectories, two cars, three laps, base pace 1.0 and a
300-second limit. The first lap starts from rest; compare flying laps after it
with the saved 1:21.503 pushlap. The default 400 km/h target ceiling sits above
the native speed plan and does not constrain its approximately 348 km/h targets.
The native physics determine actual speed. Broad leader slowing is disabled.

Cars start on their assigned trajectories at 7 m grid intervals. The default
assignments spread car indices across the bank. `--start-line 0` starts everyone
on the qualifying line for controlled comparisons. `--fixed` disables planned
switches while retaining traffic control. `--laps`, `--seconds`, `--racers`,
`--trajectories`, `--seed` and `--output` control the experiment. Outputs must use
an empty directory under `Build`; timestamped defaults preserve earlier runs.

Optional `--normal-speed-kmh` and `--boost-speed-kmh` restore the speed-cap
experiment. A fresh belief of an opponent within `--boost-distance` ahead grants
the higher allowance, held for up to 12 seconds after the latest qualifying
estimate. It ends early after a pass clears by 12 m. The target ceiling rises at
10 m/s per second and falls at 2 m/s per second. Trajectory profiles and traffic
limits still apply. This changes target speed, not engine power or drag.
`--leader-scale` below 1 re-enables the historical broad pace reduction.
`--free-rollout` omits traffic braking from ego forecasts for comparison.

`discrete-live` uses the existing Python/Unreal bridge and requires the existing
package from `make package`. Native results below do not verify rendering or a
live graphical session. `Source/` and `Content/` remain unchanged.

## Fast trajectory bank

Trajectory zero retains the saved line, controller settings and all trained
per-node speed multipliers. Every speed profile comes from the existing native
`Rebuild` implementation, including speed-dependent braking and the saved lateral
and braking safety settings. The reference profile integrates to 79.16 seconds;
execution produces the approximately 81.51-second flying lap. Predicted profile
times and achieved laps are different measurements.

Alternatives use smooth periodic perturbations around the saved line, with more
variation on straights and less through corners. A smoothed signed-curvature
envelope avoids introducing rapid lateral oscillations. Every accepted pair is
at least 0.30 m RMS apart across the lap. This does not create 100 physical lanes;
local sections can coincide.

Each candidate must complete a valid native three-lap stint, including track
limits and barrier checks. The generator first tries the trained speed settings,
then multiplier corrections of 2%, 4% or 6% if the changed geometry needs them.
Trajectory zero keeps its exact trained settings. Candidates slower than 110%
of the reference pushlap are rejected. The recorded 100-line bank spans native
pushlaps of 81.503 to 85.750 seconds and profile times of 79.161 to 83.395 seconds.
These checks validate fixed trajectories in isolation, not arbitrary merges or
traffic encounters.

The first preparation took about 107 seconds on this laptop. Native-validated
arrays are cached under `Build/discrete-racing/banks`. The key includes the
canonical reference policy, bank code, native library, data files and trajectory
count. Atomic writes prevent partial cache files. Subsequent model setup is
roughly a second, including the reference tracking trace. Arrays and value tables
are shared across cars; beliefs and transition state are separate.

## Planning and control

The ego state includes source and destination trajectory, station, speed and
transition progress. Actions select a target ID. A quintic blend takes at least
60 m and approximately two seconds of current-speed travel. A new switch waits
for the current one to finish.

Transitions require lateral-grip margin, a low-curvature source and destination
section covering the blend plus 80 m, less than 1 m tracking error and heading
alignment within 0.08 radians. On clear track, switches can only move toward a
trajectory with a faster validated full-lap time. This prevents optimistic local
value estimates from causing unnecessary, slower or unstable line changes. In
traffic, the planner can choose a slower line to avoid a blocked corridor.

Each car maintains separate categorical beliefs over opponents' hidden trajectory
IDs, with station and speed estimates, position variance and lateral motion.
Measurements within 160 m use the simulator telemetry directly by default.
`--measurement-noise 1 --dropout 0.12` enables the previous injected sensor
stress. Hidden trajectory IDs still make intent and future transitions uncertain. Missing
observations increase uncertainty. Opponent line IDs and intended actions are
not observed. Independent beliefs omit correlations and detailed intent.

Offline discounted value iteration solves the trajectory-by-station graph with
nine candidate macro-actions per state. Edges span 16 samples and reward progress
minus travel time and switching cost, discounted by `exp(-edge_seconds / 12)`.
Initialization fails unless the maximum Bellman update reaches the requested
0.01 tolerance before the iteration limit. The current table takes 48 iterations
at residual 0.00818.

Online decisions run at 5 Hz with staggered phases; control runs at 120 Hz. At
most 16 candidates receive three-second rollouts in 0.25-second increments. Ego
forecasts include speed-dependent braking, both source and target speed profiles,
the speed ceiling and belief-based traffic limits. Eight stratified trajectory
samples per opponent approximate collision risk. The offline table supplies the
terminal value. Opponent longitudinal forecasts still assume constant speed.
This is an approximate factored-belief rollout, not an exact belief-space POMDP
solution or a converged multi-agent equilibrium.

Traffic limits enter the same target-speed controller used for qualifying,
instead of overriding its pedals afterward. A reference flying-lap trace records
the qualifying controller's normal tracking errors by station. Recovery trims
target speed only when deviation exceeds that local envelope by 0.3 m. This
preserves intentional corner cutting while correcting disturbed following states.
It is a brief tracking correction, not a fixed pace penalty.

## Measurements and limits

Current results on the laptop, with three laps per stint:

| Configuration | Flying laps, s | Finished | Native contacts |
| --- | ---: | ---: | ---: |
| Unrestricted solo | 81.514 / 81.514 | 1/1 | 0 |
| Unrestricted two cars, seeds 7/19/41 | 81.50 to 81.81 | 2/2 in each run | 0 |
| Unrestricted six cars, seed 7 | 81.50 to 83.48 among finishers | 5/6 | 0 |
| Solo, 280 km/h target cap | 89.289 / 89.285 | 1/1 | 0 |
| Solo, 310 km/h target cap | 84.983 / 84.983 | 1/1 | 0 |
| Two cars, 280/310 allowance | 88.86 to 89.29 | 2/2 | 0 |

The unrestricted two-car runs completed all 18 requested laps validly and reached
351.9 km/h. No current run produced an overtake. The six-car run retired one car
for track limits, so full-speed pack reliability remains unresolved. Sensor-stress
cases with injected noise and dropout also remain less reliable.

The matched solo cap difference is now **4.305 seconds per flying lap**. The old
0.10 to 0.20-second result measured a deficient slow baseline. With native speed
profiles restored, the penalty behaves as expected on the fast sections. Tracking
recovery contributes a small correction under the 280 cap.

The final three-seed two-car frame p99 ranges from 1.98 to 3.47 ms; measured maxima
range from 2.16 to 5.02 ms. The six-car run measures 8.55 ms p99 and 10.16 ms maximum.
Peak process RSS is about 107 MiB. These timings exclude rendering and file writes.

Each run saves config, native results, trajectories, per-car telemetry, replay,
`trajectory-checks.csv`, `passes.csv` and `summary.json`. Native trajectory checks
report isolated fixed-line stints. Race results separately report completed laps,
DNFs, contacts, actual speeds, recovery time, switches and inference timings.
Valid recorded laps do not imply that every car finished the requested stint;
check `all_stints_valid`, `finished` and `failures`.

A clean pass requires a reversal of unwrapped race order with a 5 m centre gap
while both cars are active. Native body contacts retire both cars. A corner pass
uses absolute yaw rate above 0.1 rad/s as a proxy. Finished and retired cars
cannot generate passes. The replay's footprint outlines are approximate visuals;
native contact checks determine the recorded result.

Frame timings cover two 120 Hz steps, including all active policies and native
vehicle stepping. Rendering and telemetry writes are excluded. A measured maximum
is not a worst-case frame-rate guarantee. `--synchronized` stresses decisions in
the same frame; the normal staggered schedule spreads them out.

Heavy jobs use the existing resource guards, at most 4 GB per experimental job,
no swap, and a stop at 9.8 GB measured machine use. Local CI uses the 1.5 GB native
guard. Repository growth stops at 4 GB above the persistent storage baseline,
leaving room under the 5 GB budget. Do not reset
`Build/discrete-racing/storage-baseline.txt`. The shared model arrays use about
9.2 MB; the native preparation cache is about 1.6 MB.

See `peak-pace-results.json` for current measurements, controls and remaining
failures. Earlier experiments remain in `results.json`, `overtaking-results.json`
and `speed-cap-results.json`. Their 118-second heuristic profiles, broad 55%
leader slowdown and resulting races are historical results, not the current
performance baseline.
