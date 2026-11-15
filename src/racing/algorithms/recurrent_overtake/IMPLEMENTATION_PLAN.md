# Independent recurrent overtaking pilot

## Purpose

Build a **separate racing approach** on the existing `arjun/dev` project branch: a recurrent RL attacker that learns tactical overtaking decisions under uncertainty about how the opponent will defend. The experiment asks whether remembering earlier opponent behavior improves clean passes or safety compared with a policy using only the current observation.

**Independence rule:** Implement the tactical controller, scripted opponents, data collection, and learning code in `src/racing/algorithms/recurrent_overtake/`. Use the shared `racing.helpers` simulator and racing-line utilities. Do **not** import, copy, or require JT's `rl_overtake`, `overtake`, or `catch_up` code. JT's approach can be compared later if both are available, but it is not a prerequisite or a training component.

Research basis:

- [Hausknecht and Stone, Deep Recurrent Q-Learning for Partially Observable MDPs](https://arxiv.org/abs/1507.06527): an LSTM lets a Q-network use observation history.
- [Song et al., Autonomous Overtaking in Gran Turismo Sport Using Curriculum Reinforcement Learning](https://arxiv.org/abs/2103.14666): train on easier racing interactions before harder overtaking. Their method uses continuous-control SAC; **this pilot adapts the curriculum idea to tactical DRQN**, not their SAC implementation.
- [Sutton, Precup, and Singh, options and the semi-MDP framework](https://www.sciencedirect.com/science/article/pii/S0004370299000521): relevant if a pass tactic stays active across several decision intervals.

## What exists on `arjun/dev`

- `src/racing/helpers/environment.py`: synchronous headless `RaceEnvironment` with `reset()` and `step()` at 120 Hz, car contact, results, and nearby opponent observations.
- `src/racing/helpers/line.py`: `RacingLineDriver`, which converts a target racing line and speed plan into steering, throttle, and braking. Its `sample(station)` method can be overridden to follow a smooth offset line.
- `src/racing/helpers/policy.py`: loads the optimized Silverstone line. Policy nodes include left/right track room.
- `src/racing/helpers/racing_dataclasses.py`: `Action`, `CarState`, and `Observation`.
- `src/racing/helpers/simulator.py`: can reset a car at a specified station and lane.
- The local `.venv` has `pydantic`, but currently lacks PyTorch, NumPy, and Gymnasium. Add only the dependencies needed for the pilot, preferably as optional training dependencies. A Gymnasium wrapper is useful later if required for a demo; it is not required to train DRQN against `RaceEnvironment`.

Read the repository's `AGENTS.md` before coding. This document is on `arjun/dev` as requested; follow the repository's contribution workflow when starting implementation. Do not change the 3D simulator or native physics.

## Racing task and POMDP

Start with one attacker and one scripted defender. The attacker sees its own motion, the visible opponent's position and motion, and upcoming track geometry. The **defender's policy type** is selected at the start of the encounter but is hidden from the attacker. Candidate types are:

1. `hold`: stay near the normal racing line.
2. `protect_left`: move toward the left passing corridor when threatened.
3. `protect_right`: move toward the right passing corridor when threatened.
4. `reactive`: respond to the attacker's chosen side; reserve this type for evaluation initially.

Each defender should use the same underlying racing-line controller and a modest, fixed pace range. The scripted behaviors must commit to smooth, safe moves, leave car-width room, and avoid sudden changes under braking. They are *training opponents*, not learned policies. Randomize defender type per episode without placing the type label in the attacker's observation.

This is a POMDP because the current observed car positions need not reveal which policy the defender will follow next. To make memory genuinely relevant, design encounters where a defender can return to the normal line after showing its preference. A later snapshot may look identical for two defenders even though their previous moves reveal different tendencies. If each type is immediately obvious from one snapshot, a recurrent policy has little reason to outperform a memoryless one.

The simulator currently exposes detailed `CarState`, including grip and recent controls. Do not claim those are hidden unless the learner's observation function actually removes them. The pilot's primary hidden variable is opponent policy/intent.

## Tactical action interface

Use a small discrete action set, chosen roughly every 0.4–0.5 simulated seconds:

| Action | Intended behavior |
| --- | --- |
| `follow` | Stay on the racing line with a safe gap. |
| `prepare` | Increase gap slightly to seek a better corner exit. |
| `pass_left` | Start a smooth left-side passing line when room is available. |
| `pass_right` | Start a smooth right-side passing line when room is available. |

Implement an **independent tactical driver** by composing or subclassing `RacingLineDriver`. Its low-level controller follows a smooth lateral target and speed plan; the RL policy only chooses the tactic. The driver must implement its own:

- Track-room and car-width checks for valid left/right actions.
- Smooth lateral target changes and a minimum commitment period so the car does not oscillate between sides.
- Longitudinal following/braking guard when another car occupies the intended corridor.
- Abort and return-to-line behavior when a corridor closes, the next corner is unsafe, or the pass times out.
- A controlled merge after passing. Count a pass only after the attacker is clearly ahead and both cars remain active.

These rules should be small and inspectable. Before any RL training, manually force each tactic in a few encounters to confirm that the controller can complete a clean pass and can safely abort. Otherwise an RL failure would mainly measure an incapable actuator.

## Implementation stages

### 1. Build the independent driver and scripted defenders

Create modules under `recurrent_overtake/` for the driver and defender behaviors. Use `RacingLineDriver.sample()` for the offset path, bounded by the track room in policy nodes. Use the shared physics and `RaceEnvironment`; do not depend on another algorithm directory.

Run short, deterministic encounters with a forced `follow`, `pass_left`, and `pass_right` action. Record contacts and off-track events. Tune only the controller's basic feasibility and safety before training. Save the exact controller settings so every learning baseline uses the same actuator.

### 2. Define observations and encounter splits

At each tactical decision, construct a normalized numeric vector from:

- Signed gap and closing speed.
- Ego and opponent speed, lane relative to the racing line, and heading.
- Opponent lane change since the previous decision.
- Available room on both sides and upcoming speed/turn profile.
- Lap position as sine/cosine and the previous tactic.

Include a valid-action mask. Do not include defender type, a future opponent action, or access to hidden simulator internals. If the opponent is outside visible range, use an explicit visibility flag and neutral placeholder features.

Create a fixed scenario manifest with training and held-out evaluation seeds, start stations, gaps, and defender paces. Keep `reactive` out of training for the initial unseen-style test. Use the same held-out encounters for every policy and avoid tuning on those results.

### 3. Collect tactical transitions

Write an encounter runner using `RaceEnvironment`. It should warm both cars to a stable racing speed, then step physics at 120 Hz while recording one transition per tactical decision:

`(observation, mask, action, discounted_reward_during_action, duration, next_observation, next_mask, terminal)`.

Store episode boundaries so LSTM replay never crosses between encounters. Define a clean pass as the attacker reaching a chosen clearance (for example 9 m) while both cars are running, without contact or a track-limit failure. Track *any pass*, *clean pass*, contact, off-track, relative progress, and elapsed time separately.

Start with a simple reward: relative progress plus a clean-pass bonus, with a small time cost and large penalties for contact/off-track. Write down the weights and hold them fixed for the first DQN-versus-DRQN comparison. If actions last `k` tactical intervals, accumulate `R = Σ(i=0..k−1) γ^i r_i` so the later semi-MDP target is mathematically consistent.

### 4. Establish independent baselines

Before training DRQN, evaluate:

- Always `follow`, to check safe pursuit.
- A small hand-coded policy that chooses an open side when close enough, to show the actuator permits overtakes.
- Uniform random **valid** tactics, to check the task is learnable beyond chance.

Use the same scripted defenders and held-out scenarios. None of these baselines requires JT's code.

### 5. Train feedforward DQN and DRQN

Use the **same feature vector, actions, reward, safety rules, scenarios, and training budget** for both networks. A compact MLP is enough for DQN; DRQN adds one LSTM layer (64 hidden units is a reasonable first setting) before the four Q-values. Reset the recurrent hidden state at the start of every encounter.

Use epsilon-greedy exploration among valid actions, a target network, and replay. For DRQN, replay within-episode sequences with a short burn-in followed by learning steps. Apply masks in both action selection and target computation. With variable-duration tactics, the target is:

`Q_target = R + γ^k max(valid next actions) Q_target_network(next_history, action)`

The second term is zero at a terminal transition. Start with a short smoke run to check finite losses and sensible action counts, then choose a larger training budget based on actual simulator throughput. Save weights, feature normalization, action order, seed, and configuration under ignored `Build/racing/recurrent_overtake/`.

Use a simple curriculum: first train against `hold`, then sample `hold`, `protect_left`, and `protect_right` per episode. Do not train the defender simultaneously. Record exactly when the curriculum changes.

### 6. Evaluate the memory hypothesis

Run the hand-coded baseline, DQN, and DRQN **without exploration** on identical held-out encounters for each defender type. Report clean passes, any passes, contacts, off-track episodes, mean relative gain, and elapsed time as counts and rates. Include `reactive` as an unseen type. Check a few complete multi-lap races because a short pass encounter can miss a later unsafe merge.

DRQN supports the memory hypothesis only if it improves over the feedforward DQN with the same features and actuator. If both learned policies improve over a hand-coded policy, that demonstrates learning but does not isolate the value of history. If DRQN fails, inspect whether the opponent types can actually be inferred from history, whether the controller masks too many actions, and whether training encounters produce enough clean-pass examples.

**Optional external comparison:** After this independent pilot works, run JT's tabular Q policy on the same test manifest if his branch is available. Report it as a separate system comparison; do not use its controller, data, reward code, or policy during development of this approach.

## Deliverables

- Independent code only under `src/racing/algorithms/recurrent_overtake/` (plus minimal dependency metadata if needed).
- A reproducible training command and saved checkpoint under `Build/racing/recurrent_overtake/`.
- Machine-readable scenario manifest and evaluation results with seeds.
- A short report stating whether history helped, safety costs, runtime, and the limits of the result.

## Suggested first Codex task

> Read `src/racing/algorithms/recurrent_overtake/IMPLEMENTATION_PLAN.md` and `AGENTS.md`. Implement stages 1–3 as a standalone approach using only `racing.helpers` and new code inside `recurrent_overtake/`. Do not import or copy JT's algorithms. First demonstrate that forced pass-left/pass-right tactics can produce clean passes or safe aborts against scripted defenders, then build the fixed scenario split and tactical transition collector. Keep the native simulator unchanged.
