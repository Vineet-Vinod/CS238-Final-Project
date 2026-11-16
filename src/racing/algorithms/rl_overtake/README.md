# Tabular tactical racing

The second car learns when to follow, leave a setup gap, pass left, or pass right.
The existing racing-line controller supplies steering and speed control at 120 Hz.
A small Q table selects tactics from discretized gap, closing speed, upcoming speed
profile, available passing room, and one of 24 track sectors. Passing actions persist until completion or
an abort; follow/setup decisions occur every 45 simulation ticks. Invalid passing
lanes and slow-corner pass initiations are masked. For an unseen gap bin, inference
can use a learned neighboring gap bin only when sector, closing-speed bin, geometry,
and lane availability match. Inference does not insert states or update Q values. Smooth lateral targets and a longitudinal following shield are
handwritten, so this is tactical RL rather than end-to-end learned driving.

This follows the options/Semi-MDP approach of
[Sutton, Precup and Singh (1999)](https://www.sciencedirect.com/science/article/pii/S0004370299000521).
The update is `Q += alpha * (reward + gamma**duration * max_valid_Q_next - Q)`.
Duration is measured in tactical decision intervals. Option rewards combine relative
progress, a small elapsed-time penalty, a clean-pass bonus, and penalties for contact
and leaving the track. The defender additionally receives a forward-progress bonus. Terminal transitions do not bootstrap. Four backward replay sweeps per episode
propagate sparse outcomes through earlier decisions. The discretized state
is an approximation, not a claim that the underlying problem is fully Markovian.

Training first learns the attacker against a passive leader at randomized stations,
gaps, and leader paces (0.88–0.90). The optional second stage freezes the attacker
and learns defender choices: hold, offset left, or offset right. This avoids changing
both players simultaneously. A defender holds its committed target when overlapped;
the shield is a practical guard, not a collision guarantee.

## Reproduce

Use the existing `.venv` and native physics library (`make ai-build` on Linux).
The integrated macOS wrapper supports `native` and `race`. See
[macOS demos](MACOS_DEMOS.md) for the local live-bridge setup and validation limits.

```sh
.venv/bin/python -m racing.algorithms.rl_overtake.train \
  --episodes 260 --co-train-episodes 120 --seed 42 \
  --output Build/racing/rl_overtake_experiment
.venv/bin/python -m racing.algorithms.rl_overtake.train --evaluate-only \
  --policy Build/racing/rl_overtake_experiment/policy.json \
  --output Build/racing/rl_overtake_evaluation
.venv/bin/python -c 'from racing.algorithms.rl_overtake import main; raise SystemExit(main())'
.venv/bin/python -m pytest -q src/tests/test_rl_overtake.py
```

`--co-train-episodes 0` runs attacker-only training.
`--initial-policy PATH --episodes 0` freezes an existing attacker while training
its defender. Despite its inherited CLI name,
this parameter now controls frozen-attacker defender training. `--export-default`
explicitly replaces the packaged policy. Otherwise training writes only under
`Build`. Outputs include the attacker-only checkpoint, final policy, episode
history, and benchmark JSON. Training seed and episode counts are stored in the
policy metadata. Evaluation never updates Q values.

The benchmark uses eight fixed stations and two initial gaps (18 m and 28 m),
separate from the randomly drawn training starts. All methods get the same two-second
on-line warmup with tactics disabled. Passing means being at least 9 m ahead while
both cars are active; a clean pass also requires neither car to contact a car/barrier
or violate track limits. Failed opponents cannot count as overtakes. An untrained
Q-table control uses the same controller, masks, and shield as the trained policy.
The older heuristic has its own controller and is therefore a system baseline,
not a pure learning ablation. Encounter tests stop at passing clearance; full races
separately check merging, survival, valid laps, and race time.

These experiments use a faster attacker (1.0 on-line, 0.975 off-line) against a slower
leader. It returns to safe pace after completing a pass. They do not establish equal-pace passing, human interaction, generalization
to another circuit, or optimal defensive racing.

## Verified results (macOS native headless simulation)

The bundled attacker was learned in 180 seed-42 episodes; the final defender was
learned in 80 additional episodes with that attacker frozen. The final fast-section
mask and unseen-gap fallback were added after attacker training. Training anew with
the current code can therefore produce a different table; benchmark the bundled
policy to reproduce these exact results:

```sh
.venv/bin/python -m racing.algorithms.rl_overtake.train --evaluate-only \
  --policy src/racing/algorithms/rl_overtake/policy.json \
  --output Build/racing/rl_overtake_verified
```

Each row below is 16 encounters. Off-track counts include either car; events can
overlap. These fixed scenarios were used during development, so they are a regression
benchmark, not an untouched test set or a multi-seed statistical study.

| Attacker | Defender | Clean passes | Contact episodes | Off-track episodes |
| --- | --- | ---: | ---: | ---: |
| Untrained table | Hold | 0 | 0 | 0 |
| Previous heuristic | Hold | 0 | 13 | 1 |
| Learned table | Hold | 9 | 2 | 2 |
| Learned table | Inside | 1 | 1 | 3 |
| Learned table | Outside | 0 | 0 | 2 |
| Learned table | Adaptive heuristic | 0 | 0 | 3 |
| Learned table | Learned defender | 0 | 0 | 2 |

In the three-lap grid-start regression, the learned attacker passes the passive
leader and finishes in 266.658 s versus 272.992 s (6.333 s ahead). Both complete all
three laps validly with zero contact. Switching only the leader to the learned
defender prevents the pass: the defender finishes in 272.267 s and attacker in
272.683 s, again with all laps valid and zero contact. The adaptive heuristic also
prevents the pass; there is no demonstrated advantage of learned defense over that
heuristic. The attacker does not yet reliably beat active blocking, and varied-start
encounters still expose contacts and track-limit failures.

Ruff and strict mypy pass. The RL tests cover the clean full race, learned defense,
frozen-attacker training, warmup isolation, masked duration-aware backups, replay,
persistence, and inference without table mutation. The repository's existing native
reference test fails on this machine by 0.000097624 s (81.503351876 observed versus
81.503254252 expected with a 0.000001 s tolerance). Simulator code and that test have
not been changed.
