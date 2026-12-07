# 005 · Can the DRQN keep a race close?

In [Experiment 003](../003-defender-decision-weight/README.md), both DRQNs learned to use a scripted defender cue when choosing whether to pass. In [Experiment 004](../004-five-drqn-race/README.md), five equally paced copies of seed 825 retained their starting positions for three laps. Here a rival with a scripted pace lets us measure overtaking and the team's goal of a finish gap under five seconds separately.

## Design

Twelve deterministic, headless Silverstone races combine two frozen Experiment 003 checkpoints (training seeds 824 and 825), two staggered grid slots for the DRQN (8 m ahead or behind), and three rival pace profiles. The rival uses the shared traffic-aware `follow_line` driver. It scales the racing line's target speeds by 0.90 throughout, by 0.70 throughout, or by 0.90 for the first 60 simulated seconds and 0.70 thereafter. Its actual speed varies with the track and nearby traffic. The DRQN uses the live-race driver, greedy selection, and intact recurrent memory. Its nominal pace is 0.90. The race seed is 42 in every condition.

The primary measure is the absolute difference in finish times, with success below 5 s. We also count changes of running order confirmed by a lead of at least 2 m while both cars are racing, car-to-car contacts and invalid recorded laps. A position change counts even if the controller never logs a completed merge. We record lead and speed at 10 Hz until the first finish and score running order at the simulator's 120 Hz. Each steady-90 and slowdown pair had identical logged trajectories through 60 s.

## Results

Positive values mean the DRQN finished ahead. The two outcome columns show seconds at the finish. The last column counts passes by the DRQN across the two checkpoints.

| DRQN grid slot | Rival target pace | Seed 824 (s) | Seed 825 (s) | DRQN passes |
| --- | --- | ---: | ---: | ---: |
| Ahead | 90% | +2.08 | +2.08 | 0 |
| Ahead | 90% → 70% | +60.35 | +60.35 | 0 |
| Ahead | 70% | +73.82 | +73.82 | 0 |
| Behind | 90% | −3.34 | −2.94 | 0 |
| Behind | 90% → 70% | +48.86 | +34.43 | 2 |
| Behind | 70% | +49.12 | +59.07 | 2 |

All four steady-90 races met the five-second target. None of the eight races with a slower rival did. The DRQN passed in all four slower-rival races where it started behind. The rival made zero passes. Both cars finished all 12 races, with 72 valid laps and zero contacts.

When the DRQN started ahead, its three lap times were 93.04, 88.32 and 88.32 s in every condition. Its speed was identical across rival profiles at the recorded precision (0.0001 m/s) while both cars raced. When seed 825 started behind, it finished 2.94 s behind the steady-90 rival. From the same start against the rival that slowed at 60 s, it took the lead at about 169.4 s and finished 34.43 s ahead.

The slower rival created an opportunity for the DRQN to pass, after which the gap grew. The observation encodes a target ahead or a pass in progress, and the four tactics control following, preparation and the passing side. The checkpoint was trained on pass outcomes. These races expose a separate need for control over race pace while leading. The comparison covers one scripted driving style and two checkpoints on one circuit. It measures responses to changes in target speed. Evidence about enjoyment, skill estimation or behavior against real players would require human driving data.

[Figure (PDF)](figures/opponent-pace.pdf) · [Figure (PNG)](figures/opponent-pace.png) · [Per-run metrics](metrics.json)

Figure A follows seed 825 from the rear grid slot. A positive lead puts the DRQN in first place. The dotted line marks the rival's scheduled pace change. Figure B shows every finish, with the five-second target shaded.

## Reproduction

Use simulator and driver revision `71375c278c2d4b7cd4e816edb43894e4de3f4019` with this directory's evaluation scripts. Run from the repository root with the existing PyTorch environment and both Experiment 003 checkpoints. The metrics record their SHA-256 hashes. Each race writes its configuration, signed lead and speeds, final results, and controller counts underneath the output directory. Use a fresh directory for each reproduction.

```sh
record=experiments/005-opponent-pace
run=$(mktemp -d "$PWD/Build/racing/opponent-pace.XXXXXX")
OMP_NUM_THREADS=1 .venv/bin/python "$record/run.py" "$run"
uv run --no-project --python 3.12 --with 'matplotlib==3.11.2' python "$record/plot.py" "$run" "$run/figures"
```

The original raw output is in `Build/racing/005-opponent-pace/`. Checkpoints are in `Build/racing/003-defender-decision-weight/drqn-{824,825}/checkpoint.pt`.
