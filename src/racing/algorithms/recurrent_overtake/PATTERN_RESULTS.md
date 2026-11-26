# Silverstone defender pattern experiment

## Method

Each tactical driver follows the nearest visible opponent ahead by signed track distance and locks
that target during a pass and its merge or abort. The 22 features describe that target. Surrounding
traffic independently constrains passing and merging, including cars alongside or closing from
behind. A target change or visibility loss clears the lane difference feature and each car's LSTM
state. Replay records target boundaries, starts a new recurrent sequence at each boundary, and
uses zero state for the bootstrap into a new target segment.

This is a controlled two-car task with one passing window. A scripted defender first moves
laterally and returns near its line. Its cue predicts whether it will later leave the lane open
or move into it and briefly increase pace. Before the window, the attacker follows while recording
observations twice per second. At the window, the policy chooses a valid tactic and the driving
controller executes it for up to 14 seconds. The paired cases use nearly matching inputs at the
window. Position, gap, pace, cue timing and size, and response timing vary across instances.
The reward charges 4 for committing to a pass and discounts a clean-pass bonus of 10 or a
contact or track-limit penalty of 20 over the execution window. Waiting without a safety event
earns zero. This design measures tactical recognition in a controlled encounter rather than
free-running race performance.

## Forced development runs

The gate qualified 26 of 30 candidate pairs. Identical masks offered follow, prepare, and one
pass side in each qualified pair (19 left, 7 right). Forced passes succeeded in all 26 open
cases, averaging +4.76 reward. All 26 closing cases aborted the forced pass and earned −4,
with zero contacts and track-limit failures. Following or preparing earned zero in both
types. The earlier observed defender-lane gap between members of a pair peaked at 0.64–2.36 m.
The maximum per-feature difference in the normalized inputs at the gate ranged from 0.003 to
0.030. The measured cue peak preceded the gate by 7–10 decisions (3.5–5.0 s).
Replay ran from the start of the target segment with a 19-transition window and no burn-in.

## Training

Each run used the same reward, masks and driving controller and performed 200 encounters and
1,600 optimizer updates. The two architectures saw the same order of scenarios for each seed.
Times are concurrent CPU wall times measured on the Mac.

| Policy | Seed | Simulator steps | Optimizer updates | Wall time |
| --- | ---: | ---: | ---: | ---: |
| DQN | 824 | 482,793 | 1,600 | 48.2 s |
| DRQN | 824 | 481,036 | 1,600 | 57.5 s |
| DQN | 825 | 497,821 | 1,600 | 48.6 s |
| DRQN | 825 | 514,912 | 1,600 | 58.5 s |

## Two-car results on held-out instances

The 48 encounters formed 24 pairs. All pairs had matching masks and permitted both waiting
and passing. Forced evaluation confirmed opposite best choices in 23 pairs. At the remaining
open start the pass aborted, so waiting was best in both counterparts. These cases all
remain in the results. The largest normalized gate-feature difference was 0.164 across
all pairs. The development qualification threshold of 0.030 was used only for training.

| Policy | Clean merged passes | Attempts against closing defenders | Contact | Track-limit failures |
| --- | ---: | ---: | ---: | ---: |
| Hand-coded | 23/48 | 24/24 | 0 | 0 |
| DQN 824 | 15/48 | 14/24 | 0 | 0 |
| DRQN 824 | 16/48 | 16/24 | 0 | 0 |
| DRQN 824, zero state | 23/48 | 24/24 | 0 | 0 |
| DQN 825 | 0/48 | 0/24 | 0 | 0 |
| DRQN 825 | 0/48 | 0/24 | 0 | 0 |
| DRQN 825, zero state | 0/48 | 0/24 | 0 | 0 |

For each checkpoint the normal and zero-state runs received identical inputs and masks through
the gate. Seed 824's memory changed 16/48 decisions, all from pass to wait. Nine changes agreed
with the forced result and seven moved away from the better choice. There were 16 paired clean
passes with both variants and seven with zero state alone. Seed 825's memory changed 0/48
wait-versus-pass decisions and neither variant passed. Both DRQNs made the same wait/pass
choice in the open and closing versions of every pair. Memory influenced seed 824's tactics
but the experiment did not demonstrate recognition of the defender's cue.

### Two encounter traces

Cases 750008 and 750009 share a start and a right-side passing window at **8.5 s**. The earlier
cue below is the defender's observed lane offset from the saved racing line. Positive is left.
The four Q-values are ordered follow, prepare, left, right. Left is masked in both cases.

| Case | Cue at 4.5 s | Eligible at 8.5 s | LSTM state | Q-values | Tactic and outcome |
| --- | ---: | --- | --- | --- | --- |
| 750008, open | +0.77 m | Follow, prepare, right | Carried | 3.537, 0.002, 3.710, 2.881 | Follow. No pass. |
| 750008, open | +0.77 m | Follow, prepare, right | Zero | 0.372, −0.102, 0.533, 0.516 | Pass right. Clean merge at 15.37 s. |
| 750009, closing | −1.34 m | Follow, prepare, right | Carried | 3.537, 0.002, 3.710, 2.881 | Follow. No pass or contact. |
| 750009, closing | −1.34 m | Follow, prepare, right | Zero | 0.372, −0.102, 0.533, 0.516 | Pass right. Aborted after the defender closed the corridor. |

The defender was back within 1 cm of the racing line at both gates. Seed 824 changed its
decision when memory was zeroed, but it changed in the same direction for both cues.

## Three-car traffic handling

The deterministic test places blue ahead and red alongside on the left. Blue remains the
feature target and red removes the left pass from the mask. The test also supplies a red car
slightly behind and closing to verify the corridor prediction. The focused checks cover
start/finish wraparound, the target lock through overlap, visibility-loss aborts, encoder and
LSTM resets, and replay boundaries. In a separate headless smoke race with the seed 824
checkpoint, three cars completed one lap with zero contacts or track-limit failures.

## Reproduction

Run from the repository root with the existing headless simulator and optional PyTorch
environment. Pick a fresh output directory. The freeze command saves the development audit
and a manifest with 52 qualified training cases and 48 new evaluation cases. The latter
use new instances and parameter combinations in the same two passing zones.

```sh
run=Build/racing/defender-patterns-reproduction
.venv/bin/python -m racing.algorithms.recurrent_overtake.pattern_study freeze --root "$run"
for seed in 824 825; do
  for model in dqn drqn; do
    .venv/bin/python -m racing.algorithms.recurrent_overtake.pattern_study train \
      --root "$run" --seed "$seed" --model "$model" --episodes 200
  done
done
.venv/bin/python -m racing.algorithms.recurrent_overtake.pattern_study evaluate --root "$run"
```

The recorded artifacts are under `Build/racing/defender-patterns/`. Each evaluation trace
records the 22 inputs, all four Q-values, the mask and the chosen action at each decision.
The experiment leaves `Build/racing/controller-v2/` and its 48-case benchmark intact.
