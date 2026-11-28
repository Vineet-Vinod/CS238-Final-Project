# 003 · Give the passing decision half the loss

[Experiment 002](../002-defender-pattern-2k/README.md) completed 2,000 encounters per model and
seed, with 0/26 correct development pairs and 0/23 evaluation pairs for both intact DRQNs.
This study probes what the frozen LSTM states encode and tests whether directing half the loss
at the actual pass-or-wait choice helps the model use the earlier cue.

A correct pair means passing in the open case and waiting in the closing case, where forced
runs confirm those opposite choices. The first milestone is correct pairs on the familiar
development encounters for both DRQN seeds. A memory advantage also requires checking DQN
and the same DRQN with its state cleared or swapped. The original 48 evaluation encounters
are reused for comparison and have already been inspected.

## Frozen state probe

The diagnostic replays the saved 2,000-encounter DRQN decision traces and checks the resulting
Q-values against the saved outputs. It saves hidden state `h` and cell state `c` just after
processing the observation at three times: the decision nearest the scripted movement's
midpoint, the first decision at or after the scripted movement ends, and the passing window.

The two classes are the scripted cues toward and away from the intended passing lane.
A linear ridge classifier is fit separately for left and right passes with train-only input
standardization and a fixed regularization coefficient of 1. Development uses leave-one-pair-out
validation, and the evaluation fits on all 26 development pairs and predicts on 23 separate
evaluation pairs. The lane control uses the observed lane offset and its change, signed relative
to the intended passing side. The other current-only controls use the 22 observation features
or LSTM states after processing only the current observation with zero prior state.

Evaluation values below count individual cue classifications out of 46 balanced encounters.
They measure decodability by this probe.

| Seed | Moment | Lane only | Current observation | Accumulated h | Accumulated c | Current-only h | Current-only c |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 824 | During cue | 38 | 46 | 45 | 40 | 45 | 45 |
| 824 | After cue | 42 | 45 | 45 | 45 | 45 | 45 |
| 824 | Passing decision | 23 | 27 | 31 | 35 | 28 | 25 |
| 825 | During cue | 38 | 46 | 45 | 44 | 45 | 45 |
| 825 | After cue | 42 | 45 | 45 | 45 | 45 | 45 |
| 825 | Passing decision | 23 | 27 | 42 | 44 | 29 | 28 |

Both accumulated states retained some readable information at the passing decision. The
hidden-state probe fell more for seed 824, while seed 825's hidden-state accuracy stayed
above its current-only control. In development cross-validation, decision-time `h` scored
31/52 and 43/52 for seeds 824 and 825, while `c` scored 39/52 and 46/52.
Swapping the predecision states within each pair flipped **0/52** development decisions
and **0/46** evaluation decisions per seed. The largest absolute change in the evaluation
pass-minus-wait Q margin was 0.0257 for seed 824 and 0.0316 for seed 825. The states carried
information that the probe could read, and the swaps left the policy's chosen tactic group unchanged.

## Matched training change

In the prior uniform Huber loss, the passing decision is one of 17–19 scored decisions in
the complete sequence. For both DQN and DRQN, the treatment assigns half the loss to the
mean over steps where waiting and passing are both allowed and half to the mean over the
other steps. In this task the former group contains only the passing decision. The complete
observation sequence still runs through the network with gradients. A focused test verifies
that a loss computed only at the final choice reaches the earlier recurrent inputs.

The [same manifest](../002-defender-pattern-2k/scenarios.json) supplies all 52 training cases,
in identical order within each seed. Models start from scratch. The controller, reward,
masks, architectures, 19-step full-history replay, seeds (824 and 825), 2,000 encounters,
8 updates per encounter, and epsilon schedule (pilot decay then 0.12) match experiment 002.
The saved histories match the parent run's case order and epsilon at every iteration.

| Model | Seed | Updates | Simulator steps | Wall time | Cumulative training reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| DQN | 824 | 16,000 | 4,749,970 | 489.6 s | 592.44 |
| DRQN | 824 | 16,000 | 4,709,175 | 568.5 s | 2,839.21 |
| DQN | 825 | 16,000 | 5,172,664 | 496.8 s | 142.70 |
| DRQN | 825 | 16,000 | 4,656,032 | 559.6 s | 3,592.54 |

## Development milestone

Paired accuracy out of 26 familiar pairs. The parent experiment's intact DRQN and DQN
scored zero throughout. For the weighted runs, all DQN and zero-state DRQN scores were zero.

| Encounters | Weighted DRQN 824 | Weighted DRQN 825 |
| ---: | ---: | ---: |
| 200 | 0/26 | 0/26 |
| 500 | 19/26 | 19/26 |
| 1,000 | 19/26 | 26/26 |
| 2,000 | 26/26 | 26/26 |

At 1,000 encounters, seed 824 got all 19 left-pass pairs right and missed all seven
right-pass pairs. Both intact policies eventually made 26 clean passes with zero closing
attempts on the 52 familiar encounters. Both reset variants always waited at 2,000.

## Final checkpoint on the original evaluation cases

Paired scores use the 23 verified pairs. Pass and safety counts use all 48 encounters
and there are 24 closing cases. All policies recorded zero contacts and track-limit
failures.

| Policy | Seed | Correct pairs | Clean passes | Closing attempts |
| --- | ---: | ---: | ---: | ---: |
| Weighted DQN | 824 | 0/23 | 16 | 16 |
| Weighted DRQN | 824 | 23/23 | 23 | 0 |
| Weighted DRQN, zero state | 824 | 0/23 | 0 | 0 |
| Weighted DQN | 825 | 0/23 | 0 | 0 |
| Weighted DRQN | 825 | 23/23 | 23 | 0 |
| Weighted DRQN, zero state | 825 | 0/23 | 0 | 0 |
| Hand-coded | — | 0/23 | 23 | 24 |

Swapping the two predecision recurrent states within each pair reversed all 52
development and all 46 evaluation pass-or-wait decisions per seed. The paired scores
went from 26 to zero and 23 to zero, respectively. The current input and mask stayed
fixed for each intervention.

## Fresh paired encounters

Forced actions qualified 23 of the 24 new pairs. One open-corridor pass aborted, so that
pair is excluded from paired accuracy. All 48 encounters remain in the outcome counts.

| Policy | Seed | Correct pairs | Clean passes | Closing attempts |
| --- | ---: | ---: | ---: | ---: |
| Weighted DQN | 824 | 0/23 | 16 | 16 |
| Weighted DRQN | 824 | 23/23 | 23 | 0 |
| Weighted DRQN, zero state | 824 | 0/23 | 0 | 0 |
| Weighted DQN | 825 | 0/23 | 0 | 0 |
| Weighted DRQN | 825 | 23/23 | 23 | 0 |
| Weighted DRQN, zero state | 825 | 0/23 | 0 | 0 |
| Hand-coded | — | 0/23 | 23 | 24 |

No policy recorded contact or a track-limit failure. Swapping histories flipped all
46 eligible choices for each seed and reduced both intact scores from 23/23 to 0/23.
In seed 824's fresh pair 760000/760001, the open case chose pass left with a
pass-minus-wait Q margin of +4.753. With the closing history, that same input and mask
produced a margin of −4.035 and selected follow. The closing case made the opposite
change, from −4.033 to +4.754 and from follow to pass left.

The original checkpoints retained decodable information with little effect on their
choices. After the loss change, both seeds used the history associated with the cue
to choose differently in matched cases. This result covers fresh instances of the
scripted two-car task in the same two Silverstone passing zones.

## Reproduction

Training used revision `972ac314ddfea6b18a6a9d279a494d27cf022af2`. Use the existing
headless simulator and PyTorch environment. The frozen diagnostic reads the replay traces
and checkpoints from [experiment 002](../002-defender-pattern-2k/README.md). The simulator
evaluations use the original forced-action audit from the pattern pilot.

```sh
record=experiments/003-defender-decision-weight
prior=Build/racing/002-defender-pattern-2k
run=Build/racing/003-defender-decision-weight-reproduction
eval_script=experiments/002-defender-pattern-2k/evaluate.py
mkdir "$run"
cp experiments/002-defender-pattern-2k/scenarios.json "$run/scenarios.json"
.venv/bin/python "$record/probe.py" --source "$prior" --output "$run/probe"
for seed in 824 825; do
  for model in dqn drqn; do
    .venv/bin/python -m racing.algorithms.recurrent_overtake.pattern_study train \
      --root "$run" --model "$model" --seed "$seed" --episodes 2000 \
      --exploration-episodes 200 --save-at 200 500 1000 2000 --decision-loss-weight .5
  done
done
.venv/bin/python "$eval_script" --root "$run" --iteration 200 500 1000 2000
.venv/bin/python "$eval_script" --root "$run" --split evaluation --iteration 2000
.venv/bin/python "$record/probe.py" --source "$run" --output "$run/weighted-probe"
```

The [fresh manifest](fresh-scenarios.json) was fixed during training, before scoring the
final checkpoints. It contains 24 new matched starts from the same two passing zones, using
`candidates(760000, 24, 946)` and both cue types for each start. Use it after both intact
DRQN seeds achieve at least one correct development pair at iteration 2,000.

```sh
.venv/bin/python "$eval_script" --root "$run" --split fresh \
  --fresh-manifest "$record/fresh-scenarios.json" --iteration 2000
.venv/bin/python "$record/probe.py" --source "$run" --test-split fresh --output "$run/weighted-fresh-probe"
```

Recorded checkpoints, encounter logs, extracted state vectors, and raw evaluation traces
are under `Build/racing/003-defender-decision-weight/`. The parent outputs remain available
under `Build/racing/002-defender-pattern-2k/`. The [tracked metrics](metrics.json) include
all probe stages, checkpoint evaluations, and state swap results.

## Live race on macOS

Build the Mac package with `bash tools/unreal.sh package` from a checkout
whose path contains no spaces so Metal can compile the shaders. If you
package from a separate checkout, copy the entire `Binaries/Package`
directory back to the checkout with the checkpoint and Python environment.

With the bridged Unreal app already packaged under `Binaries/Package/Mac`,
run from the project root with the PyTorch environment used for training:

```sh
bash tools/unreal.sh race .venv/bin/python -m racing.helpers.session --config experiments/003-defender-decision-weight/live-race.json
```

The session starts paused with automatic gears and the camera following you.
This study's seed 825 DRQN is the only opponent and starts 7 m ahead of you.
Press P to start, W to accelerate, A and D to steer, and S or Space to brake.
M toggles automatic gears and C changes the camera. To restart the same
matchup, press Escape and run the command again.

To race against five DRQN opponents, use this preset:

```sh
bash tools/unreal.sh race .venv/bin/python -m racing.helpers.session --config experiments/003-defender-decision-weight/live-five-drqn.json
```

The five opponents load the seed 825 checkpoint and maintain their own
recurrent state. You start sixth on a staggered two-column grid with 8 m
between successive slots. The camera follows you, automatic gears are on,
and the race starts paused.
