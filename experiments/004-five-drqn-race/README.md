# 004 · Five DRQNs at Silverstone

[Experiment 003](../003-defender-decision-weight/README.md) showed that the DRQN
used defender cues in scripted encounters. This follow-up tests how that memory
affects pass attempts and running order in a three-lap race against four copies
of the same policy.

Both runs use the seed 825 checkpoint, the same staggered grid and default pace,
and greedy inference. Each car has its own recurrent state. The second run
clears both LSTM states before every decision. The simulator retires cars that
make contact. Progress is sampled at 10 Hz and includes each car's starting
setback. A completed overtake requires two running cars to reverse their order
and establish a lead of at least 2 m.

| LSTM memory | Passes started | Aborted for clearance | Completed overtakes | Valid laps | Contacts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kept | 33 | 33 | 0 | 15 | 0 |
| Cleared | 7 | 7 | 0 | 15 | 0 |

All five cars finished in grid order in both runs. In the intact run, rescoring
the same observations and action masks with zero state changed 44 of 211
pass-or-wait decisions (20.9%).

[Race-position chart (PNG)](figures/race-positions.png) ·
[PDF](figures/race-positions.pdf) · [Metrics](metrics.json)

## Reproduce the race

Use the native simulator and the PyTorch environment from Experiment 003. The
checkpoint is `Build/racing/003-defender-decision-weight/drqn-825/checkpoint.pt`
with SHA-256 `52dd89166ae6d4538029833800e221285a6688e4e33f8c326c519087f82f532a`.
If it is missing, follow the [training recipe](../003-defender-decision-weight/README.md#reproduction)
and put the resulting seed 825 DRQN checkpoint at that path.

```sh
record=experiments/004-five-drqn-race
run=$(mktemp -d "$PWD/Build/racing/five-car-race.XXXXXX")
.venv/bin/python "$record/run.py" "$run/intact"
.venv/bin/python "$record/run.py" "$run/memory-reset" --reset-memory
uv run --no-project --python 3.12 --with 'matplotlib==3.11.2' python "$record/plot.py" "$run"
```

Each run saves its configuration, sampled positions, race result and policy
diagnostics. The plotting command also writes the running order as CSV.
