# Racing experiments

Each row identifies one study. A study can contain multiple model and seed runs. Its record
describes the comparison, frozen inputs, results, and reproduction commands. Large local run
artifacts live under `Build/racing/`.

| ID | Parent | Question |
| --- | --- | --- |
| [001-defender-pattern-pilot](001-defender-pattern-pilot/README.md) | [Controller version 2](../src/racing/algorithms/recurrent_overtake/CONTROLLER_V2.md) | Does recurrent memory help distinguish a defender that leaves a passing corridor open from one that later closes it? |
| [002-defender-pattern-2k](002-defender-pattern-2k/README.md) | [001-defender-pattern-pilot](001-defender-pattern-pilot/README.md) | Does extending the same training runs to 2,000 encounters improve reward and cue recognition? |
| [003-defender-decision-weight](003-defender-decision-weight/README.md) | [002-defender-pattern-2k](002-defender-pattern-2k/README.md) | Where does cue information fade, and does emphasizing the pass-or-wait decision improve paired accuracy? |
| [004-five-drqn-race](004-five-drqn-race/README.md) | [003-defender-decision-weight](003-defender-decision-weight/README.md) | Does LSTM memory change passing decisions and race positions over three laps against four other DRQNs? |
| [005-opponent-pace](005-opponent-pace/README.md) | [004-five-drqn-race](004-five-drqn-race/README.md) | Can a frozen DRQN overtake a slower rival and keep a three-lap race within five seconds? |
