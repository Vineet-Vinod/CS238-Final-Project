# External comparison with JT's tabular policy

Historical version-1 results. For the current controller, see [CONTROLLER_V2.md](CONTROLLER_V2.md).

JT's packaged driving system was substantially better at overtaking in this benchmark, including when its attack/pass pace was capped at 0.9. It also had substantially more contact episodes. Our neural systems remained conservative and rarely passed.

## Method

JT source and packaged policy were read from local Git commit `e689f04deaa994480fe5d83dc57f7133056ffe80`. The snapshot was exported under ignored `Build/racing/external-comparison/matched-01/jt/`, not merged or copied into the independent algorithm. Remote access was unavailable, so this is a pinned local snapshot rather than a claim about JT's latest remote work.

All six systems faced the same frozen 24 evaluation scenarios: six each against hold, protect-left, protect-right and unseen reactive scripted defenders. Track starts, initial gaps, defender paces, visibility, contact/track-limit rules and the 65-second encounter budget were identical. A common eight-second equal-pace warmup ran before activating any tested attacker; the harness verified identical physical warmup states for every policy and scenario.

The attacker succeeds only when it is currently at least 9 m ahead with both cars active. A clean merged pass additionally requires actual attacker lane position within 1 m of the saved racing line and no contact or track-limit event during the encounter. The harness uses these common physical criteria for all systems, rather than either controller's internal merge target. This slightly changes timing relative to the earlier pilot, which stopped on its internal target. Both clean-clearance and clean-merge counts happened to agree here.

JT inference used its bundled Q table with exploration disabled, and the harness verified the table was unchanged. Our four final 200-encounter checkpoints ran without exploration and with fresh recurrent state per encounter. Both approaches retained their own controller, safety rules, masks, decision cadence and speed reductions. This compares complete pretrained systems; it does not isolate tabular learning versus neural learning or memory.

Pace conditions:

- JT capped: attack/pass pace 0.9, safe pace 0.89.
- JT defaults: attack 1.0, pass 0.975, safe 0.95.
- Our models: maximum pace 0.9, retaining their built-in offset speed reduction.

Equal top pace caps do not make the low-level speed plans, controllers, training distributions or training budgets identical. JT's attacker was trained against faster defenders than this scenario set. No model was retrained or tuned for this comparison.

## Results

| System | Clean merged passes | Contact episodes | Off-track episodes | Mean successful merge time (s) |
|---|---:|---:|---:|---:|
| jt-capped | 17/24 | 6/24 | 0/24 | 33.48 |
| jt-default | 16/24 | 7/24 | 0/24 | 31.97 |
| dqn-238 | 0/24 | 0/24 | 0/24 | — |
| drqn-238 | 1/24 | 0/24 | 0/24 | 59.32 |
| dqn-239 | 0/24 | 0/24 | 0/24 | — |
| drqn-239 | 0/24 | 0/24 | 0/24 | — |

JT capped achieved 70.8% clean passes with contact in 25.0% of encounters. JT defaults achieved 66.7% clean passes with 29.2% contact. Our best checkpoint achieved 4.2% clean passes and the others 0%, with no observed contact. Contact/off-track count either car; these numbers do not assign collision fault. Successful-only times concern different subsets, so they are not a paired speed comparison. Early collision termination also makes overall average encounter time unsuitable as a lap-time ranking.

### Defender breakdown (clean passes / contact episodes)

| System | Hold | Protect left | Protect right | Reactive |
|---|---:|---:|---:|---:|
| jt-capped | 6/6 / 0/6 | 6/6 / 0/6 | 2/6 / 3/6 | 3/6 / 3/6 |
| jt-default | 5/6 / 1/6 | 6/6 / 0/6 | 2/6 / 3/6 | 3/6 / 3/6 |
| dqn-238 | 0/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 |
| drqn-238 | 1/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 |
| dqn-239 | 0/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 |
| drqn-239 | 0/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 | 0/6 / 0/6 |

## Interpretation

JT is the stronger overtaking baseline for this task. It passed every hold and protect-left defender in the capped run without contact in those subsets. Protect-right and reactive encounters exposed a sizeable safety cost. Our present controllers/policies prioritize staying behind, resulting in little useful passing performance.

This does not show that tabular Q-learning is inherently better than DQN/DRQN. Controller geometry, following gaps, speed handling, masks, decision persistence, training data and policy training histories all differ. A controller or learning ablation would require a separate matched experiment. These are 24 fixed scenarios on one circuit, and the two neural training seeds reuse that same scenario set. The comparison should guide development, not be treated as a general safety guarantee or a broad model ranking.

## Reproduce

```sh
bash tools/unreal.sh native uv run --no-sync python tools/compare_overtaking.py --revision e689f04deaa994480fe5d83dc57f7133056ffe80 --output Build/racing/external-comparison/new-run
```

The command requires the Git object for JT's commit, the frozen pilot manifest, and the four checkpoints listed in `REPORT.md`. Source export, episode outcomes, physical warmup states and summary metrics are saved under the selected output. The independent learner/controller and JT's source are left unchanged.

JT policy SHA-256: `59dc12b7be41e7feacbeba0abd46e26265f4c4aec4bdfb5f0c8c3b64ca32d39d`.
Scenario manifest SHA-256: `735ff7b193744f018e118c210f797d1ee30ff797bbec3874bb6c75c7fdd62d97`.
