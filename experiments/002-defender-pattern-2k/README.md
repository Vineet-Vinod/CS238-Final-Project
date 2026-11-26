# 002 · Defender pattern training to 2,000 encounters

[Experiment 001](../001-defender-pattern-pilot/README.md) showed that the earlier cue changed
the best action, but neither 200-encounter DRQN chose correctly in both halves of any evaluated
pair. Experiment 002 tests whether additional training on the same 52 cases improves reward
and recognition. The primary metric is the fraction of pairs where the policy passes in the
open case and waits in the closing case, restricted to pairs with opposite forced-action
optima. Evidence for learned memory requires improvement over DQN and over the same DRQN
evaluated with both LSTM state tensors reset before each decision.

## Matched setup

The only training treatment is the longer budget. Each model is initialized from scratch with
seeds 824 and 825. Within each seed, both models cycle through the exact same order of the
52 frozen cases. The controller, 0.5-second observation interval, single decision window,
four tactics, action masks, and 22 input features are fixed. DQN uses a 64-unit encoder and
a four-value head. DRQN adds a 64-unit LSTM. Reward charges 4 for attempting a pass, gives a
discounted 10 for a clean merged pass, and subtracts a discounted 20 for contact or a
track-limit event. The discount is 0.99 per tactical interval. Both models replay from the
start of each target segment (19-transition window, no burn-in, 256 segments, batch size 8)
and use Adam at 0.0003, eight updates per encounter, and a target network sync every 100
updates. Each run has 2,000 encounters and 16,000 optimizer updates.

For one-based iteration `i`, epsilon is `max(0.12, 1 - (i - 1) / 160)`. This reproduces
encounters 1–200 of the pilot and stays at 0.12 thereafter. Checkpoint evaluation is greedy.
Development curves use the 26 verified pairs from the training pool, so those results measure
performance on familiar cases. The final comparison uses the pilot's 48 previously inspected
evaluation encounters, including one pair without opposite forced choices. All 48 contribute
to encounter metrics and 23 pairs contribute to paired accuracy. Neither set is used to
select an intermediate checkpoint.

The first 200 encounters matched the original history exactly in all four runs, including
scenario order, epsilon, outcomes, simulator step counts, and losses. The model, target, and
optimizer tensors also matched. Pilot and extension cumulative reward at iteration 200 was
62.16 (DQN 824), 67.65 (DRQN 824), 17.11 (DQN 825), and 14.39 (DRQN 825).

## Training reward

One iteration is one completed encounter. Reward plots use the logged sum of that encounter's
transition rewards, including the task's existing discount on the outcome. The rolling curve
starts at iteration 100, when a full window is available. Times are concurrent wall times.

| Model | Seed | Cumulative reward at 2,000 | Mean reward, 101–200 | Mean reward, 1,901–2,000 | Simulator steps | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | 824 | 519.14 | 0.365 | 0.399 | 4,826,426 | 492.2 s |
| DRQN | 824 | 711.92 | 0.420 | 0.570 | 4,670,901 | 586.2 s |
| DQN | 825 | −18.16 | 0.082 | −0.069 | 5,346,191 | 507.7 s |
| DRQN | 825 | 44.13 | 0.112 | 0.141 | 5,291,972 | 599.1 s |

| Figure | PNG | PDF |
| --- | --- | --- |
| Cumulative reward | [PNG](figures/cumulative-reward.png) | [PDF](figures/cumulative-reward.pdf) |
| 100-encounter rolling mean | [PNG](figures/rolling-reward.png) | [PDF](figures/rolling-reward.pdf) |
| Paired decision accuracy | [PNG](figures/paired-accuracy.png) | [PDF](figures/paired-accuracy.pdf) |

## Fixed development pairs

Each cell gives **correct pairs / clean passes / attempts against closing defenders**. The
denominators are 26 verified pairs, 52 encounters, and 26 closing cases, respectively.
There were zero contacts and zero track-limit failures at every checkpoint.

| Iteration | Seed | DQN | DRQN | DRQN, zero state |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 824 | 0 / 18 / 18 | 0 / 19 / 19 | 0 / 26 / 26 |
| 500 | 824 | 0 / 19 / 19 | 0 / 19 / 19 | 0 / 0 / 0 |
| 1,000 | 824 | 0 / 19 / 19 | 0 / 26 / 26 | 0 / 10 / 10 |
| 2,000 | 824 | 0 / 19 / 19 | 0 / 26 / 26 | 1 / 8 / 7 |
| 200 | 825 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 500 | 825 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 7 / 7 |
| 1,000 | 825 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 2,000 | 825 | 0 / 19 / 19 | 0 / 19 / 19 | 0 / 0 / 0 |

## Final comparison on the pilot's 48 evaluation cases

Arrows show **pilot at 200 → extension at 2,000**. Correct pairs are out of 23, clean passes
are out of 48, and attempts against closing defenders are out of 24. There were zero contacts
and zero track-limit failures in both studies.

| Policy | Seed | Correct pairs | Clean passes | Closing attempts | Mean reward per encounter |
| --- | ---: | ---: | ---: | ---: | ---: |
| DQN | 824 | 2 → 0 | 15 → 16 | 14 → 16 | 0.322 → 0.253 |
| DRQN | 824 | 0 → 0 | 16 → 23 | 16 → 24 | 0.253 → 0.195 |
| DRQN, zero state | 824 | 0 → 2 | 23 → 6 | 24 → 5 | 0.195 → 0.173 |
| DQN | 825 | 0 → 1 | 0 → 15 | 0 → 15 | 0.000 → 0.238 |
| DRQN | 825 | 0 → 0 | 0 → 16 | 0 → 16 | 0.000 → 0.253 |
| DRQN, zero state | 825 | 0 → 0 | 0 → 0 | 0 → 0 | 0.000 → 0.000 |
| Hand-coded | — | 0 → 0 | 23 → 23 | 24 → 24 | 0.195 → 0.195 |

## Reproduction and artifacts

Training used source revision `29ef5284e5a0345e4cbd35756c3532da4a226d2d`. The controller and
learner are identical to pilot revision `38a58e9fe2b5c00dba7aad70fb3ce1aef7c8946e`.
The [frozen manifest](scenarios.json) has SHA-256
`9990a9fea5b1996b852b4454fdbb5ccd33f5825483e558be7b0948f3039d6223`.
Runs used Python 3.12.14 and PyTorch 2.15.0 on Apple Silicon CPU. Plots used Matplotlib 3.9.4.

From the repository root, use the existing Python and headless setup. The comparison and
evaluator use the original forced runs and pilot outputs from `Build/racing/defender-patterns`.
Those can be regenerated with the commands in [the pilot report](../../src/racing/algorithms/recurrent_overtake/PATTERN_RESULTS.md).
Choose a fresh output directory for reproduction.

```sh
record=experiments/002-defender-pattern-2k
run=Build/racing/002-defender-pattern-2k-reproduction
pilot=Build/racing/defender-patterns
mkdir "$run"
cp "$record/scenarios.json" "$run/scenarios.json"
cp "$pilot/forced_development.json" "$run/forced_development.json"
for seed in 824 825; do
  for model in dqn drqn; do
    .venv/bin/python -m racing.algorithms.recurrent_overtake.pattern_study train \
      --root "$run" --model "$model" --seed "$seed" --episodes 2000 \
      --exploration-episodes 200 --save-at 200 500 1000 2000
  done
done
.venv/bin/python "$record/compare_pilot.py" --root "$run" --pilot "$pilot"
.venv/bin/python "$record/evaluate.py" --root "$run" --pilot "$pilot" --iteration 200 500 1000 2000
.venv/bin/python "$record/evaluate.py" --root "$run" --pilot "$pilot" --split evaluation --iteration 2000
python3 "$record/plot.py" --root "$run" --output "$run/figures"
```

The recorded run is under `Build/racing/002-defender-pattern-2k/`. Each `{dqn,drqn}-{824,825}/`
directory contains `encounters.jsonl`, `training.json`, a stdout log, and numbered checkpoints
with step counts, optimizer updates, and elapsed wall times. `evaluation/development/` contains the
four checkpoint evaluations, and `evaluation/evaluation/2000/` contains the final paired comparison
with the pilot. Per-case traces include the Q-values, inputs, masks, decisions, and outcomes.
The [tracked metrics](metrics.json) and figures preserve the main results. The checkpoints and
traces are local run artifacts.

### Did longer training improve reward?

Recent training reward rose in three of four runs. DRQN seed 824 improved most, from 0.420
to 0.570 per encounter. DQN seed 825 declined from 0.082 to −0.069. On the 48 evaluation
cases, greedy reward improved for both seed 825 models and declined for both seed 824
models, so the reward gain was seed dependent.

### Did learned memory improve recognition of the defender's cue?

The DRQN with memory scored 0/26 at every checkpoint for both seeds and 0/23 on the final
evaluation for both seeds. At 2,000 encounters, seed 824 made more clean passes while
attempting all 24 closing cases. The zero-state ablation got 1/26 development pairs and
2/23 evaluation pairs correct for seed 824. These results show that behavior changed with
additional training. They give no evidence that the LSTM learned to act on the earlier cue.
