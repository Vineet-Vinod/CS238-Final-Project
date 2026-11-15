# Recurrent overtaking pilot: implementation handoff

## Goal and research question

Train an **actual recurrent RL policy** to choose overtaking tactics in the headless Silverstone race simulator. The question is whether observation history helps the attacker make **more clean passes against defenders whose behavior is unknown** than a policy that sees only the current observation. Keep the existing racing-line controller responsible for 120 Hz steering, throttle, and braking.

This is a pilot, not a claim that recurrence will win. A negative result is useful if the experiment fairly tests the hypothesis and reports contacts, track-limit failures, and race time alongside passes.

Research basis:

- [Hausknecht and Stone, Deep Recurrent Q-Learning for Partially Observable MDPs](https://arxiv.org/abs/1507.06527): use an LSTM to estimate action values from observation history.
- [Song et al., Autonomous Overtaking in Gran Turismo Sport Using Curriculum Reinforcement Learning](https://arxiv.org/abs/2103.14666): make overtaking training easier before introducing harder opponents and collision avoidance. Their paper uses SAC for continuous controls; **this project adapts the curriculum idea to discrete tactical DRQN**, so do not describe it as a reproduction of their algorithm.
- [Sutton, Precup, and Singh, options and the semi-MDP framework](https://www.sciencedirect.com/science/article/pii/S0004370299000521): tactical choices can last different numbers of simulator steps.

## Starting point and constraints

- This plan lives on the existing `arjun/dev` branch. JT's tabular Q-learning attacker and tactical driving controller are currently on the separate `origin/feat/rl-overtake` branch (inspected at `e689f04`), **not yet in `arjun/dev`**. Before implementing stages 1–6, bring that work into the implementation branch after coordinating with the team or once it merges. Keep this plan on `arjun/dev` in the meantime.
- Read the repository's `AGENTS.md`. Put the new policy and training code under `src/racing/algorithms/recurrent_overtake/`. Do not change the 3D simulator or native physics.
- Relevant code once JT's branch is available: `src/racing/algorithms/rl_overtake/__init__.py` (attacker, defender, action masks, lane ramps, safety shield) and `src/racing/algorithms/rl_overtake/train.py` (encounter setup and reward). The headless stepping code is already on `arjun/dev` at `src/racing/helpers/environment.py`.
- The current Python environment has `pydantic` but **no PyTorch, NumPy, or Gymnasium**. Add PyTorch as an optional training dependency if using it; keep the bundled tabular policy usable without it. Gymnasium is optional for the pilot because `RaceEnvironment` already provides reset/step. If a Gym interface is later required, wrap tactical decisions rather than exposing 120 Hz controls.
- The simulator supplies detailed `CarState` fields, including `grip` and recent controls, for visible opponents within 200 m. The POMDP's hidden variable should be the opponent's **policy/defensive intent**, not grip unless grip is explicitly withheld from the learner. Do not feed the defender strategy label to the learner.

## Pilot definition

Start with **one attacker and one defender**, 65-second maximum encounters, and the existing action set:

| Action | Meaning |
| --- | --- |
| `follow` | Remain on the racing line behind the opponent. |
| `setup_run` | Leave a little gap to prepare an exit-speed advantage. |
| `pass_left` | Commit to a smooth pass on the left if the controller's mask allows it. |
| `pass_right` | Commit to a smooth pass on the right if allowed. |

Reuse JT's lane ramps, safe following control, valid-action mask, pass persistence, and abort logic. The **learned part** is the tactic selector, not the low-level vehicle controller. Fix the defender's behavior for each episode but sample it from `hold`, `inside`, and `outside` without revealing the label. Reserve `adaptive` as an unseen defender for evaluation. Randomize start station, initial gap, and defender pace, with a deliberately separate evaluation seed and station set.

The racing problem is partially observable for the attacker because the same visible car positions can arise under different defender policies. If all opponent behavior is deterministic and known to the attacker, this POMDP claim becomes weak; the hidden per-episode defender type and randomized encounters are essential to this experiment.

## Implementation stages

### 1. Establish a fair baseline

Run JT's packaged tabular policy on **new, held-out encounters** and save the results. The 16 cases in its README were used during development and should be treated as regression cases, not the test set. Record at least: clean passes, any passes, contacts, off-track episodes, relative distance gain, and encounter duration. Evaluate separately against `hold`, `inside`, `outside`, and `adaptive`.

The baseline uses a faster attacker against a slower leader. Preserve that setup for the first comparison. Add near-equal pace only as a separate stress test; do not mix it into the headline pass rate.

### 2. Expose one observation per tactical decision

Create a feature vector in `recurrent_overtake/` with normalized values such as:

- Signed gap and closing speed to the chosen opponent.
- Ego and opponent lane offsets relative to the racing line.
- Change in opponent lane offset since the previous tactical decision (a useful cue for defense).
- Ego speed, opponent speed, and current lane offset target.
- Upcoming speed profile/turn severity, available left/right room, and track position as sine/cosine of lap fraction.
- The previous tactical action and elapsed time since that decision, if needed.

Use physical measurements the racing agent could reasonably observe; omit defender strategy and any simulator-only future information. Store the numeric vector and valid-action mask at **every actual tactic selection**. Do not rely only on JT's six-part tabular state key: it omits much of the opponent movement history we want the LSTM to use.

The current `RLOvertakingDriver` calls `q_policy.select(...)` inside `act()`. Introduce the smallest clean selection hook needed for a subclass or injected selector to receive the full feature vector and mask. Keep the existing tabular path behavior unchanged. Avoid copying the entire driving controller into the new directory.

### 3. Build a short encounter collector

Adapt the setup from `rl_overtake/train.py`: reset two cars at a random station and gap, warm them up on the racing line, then launch tactics. The collector should produce one transition **per tactical choice**, not per 120 Hz physics step:

`(observation, valid_actions, action, accumulated_reward, duration, next_observation, next_valid_actions, terminal)`.

Store full episodes in replay so recurrent training never crosses an episode boundary. Reset the LSTM state at each encounter. A pass is successful only when the attacker clears the defender by the existing 9 m threshold **while both cars remain active**. Track contact and off-track independently, even if a pass occurred.

For the first pilot, reuse JT's reward components and scale: relative progress, small elapsed-time cost, clean-pass bonus, and large contact/off-track penalties. This isolates the effect of the model and observation history. Change reward design only after the first fair comparison. Make the terminal outcome and reward agree: a collision must not be counted as a clean pass.

### 4. Train a compact DRQN

Use a small MLP to encode each numeric observation, one LSTM layer, and a linear head with four Q-values. A reasonable starting size is 64 hidden units. Use epsilon-greedy exploration **only among valid actions**. Use a target network and replayed within-episode sequences; a short burn-in (for example, 4 decisions) before an 8-decision learning window is a starting point, not a fixed requirement.

Because pass actions can persist longer than follow/setup actions, use a semi-MDP target at a tactical transition:

`target = accumulated_reward + (gamma ** duration_in_decision_intervals) * max_valid Q_target(next_history, a)`

Omit the second term at terminal transitions. Apply the next-state action mask in this target, not just during action selection. Save model weights, feature normalization, action order, training seed, and configuration together. Training must not modify the packaged JT `policy.json`.

Start with a short smoke run to check that training produces finite losses and action choices. Then run a larger budget based on measured encounter throughput. Report the number of encounters and simulator steps; do not infer sample efficiency from wall time alone.

### 5. Use a simple curriculum

1. Learn against `hold` so the policy encounters successful passes.
2. Continue training with a mixture of `hold`, `inside`, and `outside` chosen per episode.
3. Increase the penalty for contacts only if the earlier stage learns to pass but does so unsafely, recording this as an explicit curriculum change.

Keep `adaptive` unseen until final evaluation. Do not train both attacker and defender simultaneously in this pilot; a changing defender would make the learning signal harder to interpret. A human driver can be a later qualitative demonstration, not the first quantitative benchmark.

### 6. Compare policies on the same encounters

Evaluate all policies without exploration on identical held-out starts, gaps, paces, and defender choices:

| Policy | Purpose |
| --- | --- |
| JT's tabular Q policy | Existing tactical RL baseline. |
| Feedforward DQN with the **same features** | Tests whether history, rather than just the new features/network, helps. |
| DRQN | Main recurrent policy. |
| Untrained/random valid-action selector | Sanity check, if quick to run. |

Report per-defender counts for clean passes, contacts, off-track episodes, and failures to pass, plus mean relative gain and elapsed time. Include at least one held-out defender (`adaptive`) and starts that were not selected during model tuning. Use multiple training seeds if runtime permits, and show individual counts rather than just percentages for a small sample. Check a few full multi-lap races separately: a short encounter can miss unsafe merging or later failures.

The pilot supports the memory hypothesis only if DRQN improves clean passing or safety over the feedforward DQN on matched evaluation cases. If both neural policies beat the tabular policy, that alone does **not** establish a benefit from memory.

### 7. Decide what to do after the pilot

- If DRQN helps on unseen defenders, expand to more defender styles and test adaptation during a multi-lap race.
- If it only helps on seen defenders, improve opponent-style diversity and check for overfitting to track sectors or starting gaps.
- If it does not help, inspect whether opponent movement is already fully captured by a single feature vector, whether the controller's action mask prevents meaningful choices, and whether rewards/encounters produce enough passes to learn from.
- If safety fails, improve the tactical safety filter or pass-abort logic before adding more model complexity.

## Deliverables for the pilot

- `src/racing/algorithms/recurrent_overtake/` with the tactical policy, feature extraction, encounter collection, training/evaluation entry point, and a short README.
- A reproducible training command with output under ignored `Build/racing/recurrent_overtake/`.
- A saved checkpoint and machine-readable evaluation results, including seeds and exact held-out scenarios.
- A short comparison explaining whether memory helped, what it cost in contacts/off-track events, and what the pilot cannot yet establish.

## Suggested first Codex task

> Read `src/racing/algorithms/recurrent_overtake/IMPLEMENTATION_PLAN.md` and the repository's `AGENTS.md` on `arjun/dev`. Check whether JT's `origin/feat/rl-overtake` work has merged; if it has not, identify the smallest safe way to integrate it before implementing stages 1–3. Keep the simulator unchanged. Establish held-out baseline encounters and produce the tactical transition collector with defender intent hidden from the attacker. Show the scenario split and baseline results before training the recurrent model.
