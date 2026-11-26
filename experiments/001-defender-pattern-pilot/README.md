# 001 · Defender pattern pilot

The [controller version 2 study](../../src/racing/algorithms/recurrent_overtake/CONTROLLER_V2.md)
found that a better overtaking controller improved clean passes, while memory showed no consistent
benefit. This pilot introduced a short two-car Silverstone task in which an earlier defender
movement predicts whether an available passing corridor will close.

The goal was to pass when the corridor stays open and wait when it closes. Forced runs verified
opposite best choices in 26 development pairs and 23 of 24 new evaluation pairs. Training used
the 52 qualified development cases, a common controller and action mask, and a reward that charges
4 per attempt and adds a discounted 10 for a clean pass or subtracts a discounted 20 for contact or
a track-limit event. DQN and DRQN shared a 22-feature input, a 64-unit encoder, and four action
values. DRQN added a 64-unit LSTM. Both trained for 200 encounters per seed (824 and 825), with
full-segment replay capped at 19 transitions and 8 updates per encounter. Epsilon started at 1,
decreased by 1/160 every encounter until it reached 0.12, and then stayed at 0.12.

On the 48 evaluation cases, DQN made 15 and 0 clean passes at seeds 824 and 825. DRQN made
16 and 0, and DRQN reset before every decision made 23 and 0. The hand-coded selector made 23.
There were no contacts or track-limit failures. Neither trained DRQN passed in the open case
and waited in the closing case of any matched pair. Memory changed seed 824's tactics without
showing that it had learned the cue.

The [original report](../../src/racing/algorithms/recurrent_overtake/PATTERN_RESULTS.md)
includes forced-action results, encounter traces, and reproduction commands for source
revision `38a58e9fe2b5c00dba7aad70fb3ce1aef7c8946e`. The original artifact directory is
`Build/racing/defender-patterns/`, including `scenarios.json`, `forced_development.json`,
`{dqn,drqn}-{824,825}/checkpoint.pt`, training logs, and `evaluation/summary.json`. The
[frozen manifest](../002-defender-pattern-2k/scenarios.json) is also checked into the follow-up.
[Experiment 002](../002-defender-pattern-2k/README.md) extends these runs and includes the
training and evaluation plots.
