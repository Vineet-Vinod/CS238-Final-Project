# Race the MCTS driver at Silverstone

Run `make mcts-race` from the repository root with the packaged simulator in
`Binaries/Package`. Use `make mcts-race POS=1` to start 7 m ahead (the default)
or `make mcts-race POS=2` to start 7 m behind. Press throttle to start,
P to pause, or Esc to exit. The default race is three laps. Use
`make mcts-race ARGS="--laps 1 --seed 7"` for a shorter race.

The policy infers a distribution over 13 validated racing lines from the
other car's observed motion. Every 0.1 s, MCTS can evaluate following and
passing on either side. When the AI leads, it also evaluates pace ceilings
from 25% to 100% in 5-point steps. The driver tracks the selected line with
grip-limited transitions, reserves room alongside the other car, and checks
short-term footprint overlap before applying braking. The leader's speed
cap ramps down from 352 to 319 km/h over three seconds after a pass.

Each run saves the configuration, results, telemetry, planner decisions, and
simulator states under `Build/online-mcts/`.

In the decision log, action IDs start with the racing lines, followed by
the pace choices from slowest to fastest, then follow/brake.
