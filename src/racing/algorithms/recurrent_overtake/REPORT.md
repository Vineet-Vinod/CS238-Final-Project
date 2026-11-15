# Pilot status and baseline evidence

The neural training and checkpoint inference code is implemented but has not run: PyTorch installation is blocked by PyPI DNS resolution. No conclusion about memory is supported yet.

These results use the fixed evaluation manifest saved alongside the reports. No controller tuning was performed against these results.

| Policy | Encounters | Clean passes | Contacts | Off track | Mean relative gain (m) |
|---|---:|---:|---:|---:|---:|
| follow | 24 | 0 | 0 | 0 | 9.98 |
| handcoded | 24 | 1 | 0 | 0 | 19.48 |
| random | 24 | 0 | 0 | 0 | 5.65 |

The baseline set has few successful passing examples. Training starts with hold-only defenders at 0.6 pace and 15 m initial gap for one quarter of the budget, then uses the original training manifest. This curriculum is identical for DQN and DRQN. Evaluate the frozen held-out set without exploration after training; do not tune on these outcomes.

Remaining evidence: execute training invariants with PyTorch installed, finite-loss smoke runs, measured larger runs with matching budgets, checkpoint reload, held-out comparison, and complete multi-lap races.

## Full-race integration and recheck

The stricter collector was rerun against all 72 baseline encounters using the unchanged frozen
manifest. Results remain 0/24 clean passes for follow, 0/24 for random, and 1/24 for hand-coded;
all have zero contacts and zero off-track episodes. Raw results and transition traces are in
`Build/racing/recurrent_overtake/verified-baselines/`.

A three-car, three-lap race with the tactical hand-coded policy also finished successfully.
Each car completed three laps with no contacts or failures. Configuration, telemetry and results
are in `Build/racing/recurrent_overtake/multilap-handcoded-01/`. This is baseline integration
evidence; learned-policy race evidence still requires PyTorch and trained checkpoints.
