"""Probe frozen DRQN states at the cue, its end, and the decision."""
import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from racing.algorithms.recurrent_overtake.__main__ import write_json
from racing.algorithms.recurrent_overtake.learning import Hidden, Policy, load_policy
from racing.helpers.config import ROOT

LABELS = ('during_cue', 'after_cue', 'decision')
REPRESENTATIONS = ('lane', 'observation', 'h', 'c', 'h_zero', 'c_zero')


def read_split(root: Path, split: str, seed: int) -> list[dict[str, Any]]:
    path = root / 'evaluation' / split / '2000'
    eligible = {case for ids in json.loads((path / 'forced_pairs.json').read_text()).values() for case in ids}
    rows = [json.loads((path / f'drqn-{seed}' / f'{case}.json').read_text()) for case in sorted(eligible)]
    if len(rows) != 2 * len({row['case']['instance'] for row in rows}):
        raise ValueError('Incomplete defender pairs')
    return rows


def scores(q: Tensor, mask: list[bool]) -> tuple[int, float]:
    valid = [i for i, allowed in enumerate(mask) if allowed]
    action = max(valid, key=lambda i: float(q[i]))
    margin = max(float(q[i]) for i in valid if i >= 2) - max(float(q[i]) for i in valid if i < 2)
    return action, margin


def replay(policy: Policy, row: dict[str, Any]) -> tuple[dict[str, Any], Hidden]:
    case, decisions = row['case'], row['decisions']
    stages = dict(zip(LABELS, (
        round((case['cue_start'] + case['cue_length'] / 2) * 2),
        math.ceil((case['cue_start'] + case['cue_length']) * 2),
        case['decision'],
    ), strict=True))
    if len(decisions) != stages['decision'] + 1 or any(d['observation'][0] != 1 for d in decisions):
        raise ValueError('Expected one continuous target through the passing decision')
    by_step = {index: label for label, index in stages.items()}
    result = {'case': case, 'vectors': {}}
    state: Hidden = None
    before_gate: Hidden = None
    with torch.no_grad():
        for index, decision in enumerate(decisions):
            if index == stages['decision']:
                before_gate = state
            x = torch.tensor([[decision['observation']]], dtype=torch.float32)
            q, state = policy.network(x, state)
            if not torch.allclose(q[0, 0], torch.tensor(decision['q']), atol=1e-7, rtol=1e-6):
                raise RuntimeError(f"State replay disagrees with saved Q-values for {case['seed']}")
            if index in by_step:
                if state is None:
                    raise RuntimeError('Expected a DRQN state')
                h, c = state
                _, zero_prior = policy.network(x)
                if zero_prior is None:
                    raise RuntimeError('Expected recurrent states from the current observation')
                h_zero, c_zero = zero_prior
                direction = 1 if case['side'] == 2 else -1
                vectors = result['vectors']
                vectors[by_step[index]] = {'time': index * .5, 'h': h.flatten().tolist(),
                                           'c': c.flatten().tolist(),
                                           'h_zero': h_zero.flatten().tolist(), 'c_zero': c_zero.flatten().tolist(),
                                           'observation': decision['observation'],
                                           'lane': [decision['observation'][i] * direction for i in (6, 7)]}
    return result, before_gate


def predict(train: list[dict[str, Any]], test: list[dict[str, Any]],
            stage: str, kind: str) -> list[bool]:
    def features(rows: list[dict[str, Any]]) -> Tensor:
        return torch.tensor([row['vectors'][stage][kind] for row in rows], dtype=torch.float64)

    x, z = features(train), features(test)
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
    x, z = (x - center) / scale, (z - center) / scale
    y = torch.tensor([1.0 if row['case']['closes'] else -1.0 for row in train], dtype=torch.float64)
    # Ridge coefficient 1 in the mean squared objective after train-only standardization.
    covariance = x.T @ x / len(train)
    weight = torch.linalg.solve(covariance + torch.eye(x.shape[1], dtype=x.dtype), x.T @ y / len(train))
    return [bool(p >= 0) for p in (z @ weight + y.mean())]


def probe(train: list[dict[str, Any]], test: list[dict[str, Any]], stage: str, kind: str,
          grouped_cv: bool = False) -> dict[str, int]:
    correct = {}
    # Separate left- and right-side fits. Each development fold holds out the complete pair.
    for side in (2, 3):
        training = [row for row in train if row['case']['side'] == side]
        testing = [row for row in test if row['case']['side'] == side]
        folds = {row['case']['instance'] for row in testing} if grouped_cv else {None}
        for fold in folds:
            group_train = [row for row in training if row['case']['instance'] != fold]
            group_test = [row for row in testing if fold is None or row['case']['instance'] == fold]
            for row, predicted in zip(group_test, predict(group_train, group_test, stage, kind), strict=True):
                correct[row['case']['seed']] = predicted == row['case']['closes']
    return {'correct': sum(correct.values()), 'total': len(correct)}


def swaps(policy: Policy, rows: list[dict[str, Any]], histories: list[Hidden]) -> dict[str, Any]:
    peers = {(row['case']['instance'], row['case']['closes']): state
             for row, state in zip(rows, histories, strict=True)}
    changes = []
    with torch.no_grad():
        for row in rows:
            case = row['case']
            decision = row['decisions'][-1]
            opposite = peers[case['instance'], not case['closes']]
            q, _ = policy.network(torch.tensor([[decision['observation']]], dtype=torch.float32), opposite)
            native, native_margin = scores(torch.tensor(decision['q']), decision['mask'])
            swapped, swapped_margin = scores(q[0, 0], decision['mask'])
            changes.append({'case': case['seed'], 'native': native, 'swapped': swapped,
                            'instance': case['instance'], 'closes': case['closes'],
                            'pass_wait_flipped': (native >= 2) != (swapped >= 2),
                            'margin_change': swapped_margin - native_margin})
    choices = {(row['instance'], row['closes']): row for row in changes}
    instances = {row['instance'] for row in changes}
    correct = {mode: sum(choices[i, False][mode] >= 2 and choices[i, True][mode] < 2 for i in instances)
               for mode in ('native', 'swapped')}
    return {'decisions': len(changes), 'flips': sum(row['pass_wait_flipped'] for row in changes),
            'max_abs_margin_change': max(abs(row['margin_change']) for row in changes),
            'correct_pairs': correct, 'total_pairs': len(instances), 'rows': changes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'Build/racing/002-defender-pattern-2k')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--test-split', choices=('evaluation', 'fresh'), default='evaluation')
    args = parser.parse_args()
    output: Path = args.output.resolve()
    output.relative_to(ROOT / 'Build')
    output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for seed in (824, 825):
        policy = load_policy(args.source / f'drqn-{seed}/checkpoints/2000.pt')
        vectors = {}
        swap_results = {}
        for split in ('development', args.test_split):
            rows = read_split(args.source, split, seed)
            states, histories = zip(*(replay(policy, row) for row in rows), strict=True)
            vectors[split] = list(states)
            swap = swaps(policy, rows, list(histories))
            swap_results[split] = {key: value for key, value in swap.items() if key != 'rows'}
            write_json(output / str(seed) / f'{split}.json', {'states': states, 'swaps': swap})
        dev, evaluation = vectors['development'], vectors[args.test_split]
        if {r['case']['instance'] for r in dev} & {r['case']['instance'] for r in evaluation}:
            raise ValueError('Development and evaluation instances overlap')
        results = {}
        for split, target in (('development_cv', dev), (args.test_split, evaluation)):
            results[split] = {stage: {kind: probe(dev, target, stage, kind, split == 'development_cv')
                                      for kind in REPRESENTATIONS} for stage in LABELS}
        summary[str(seed)] = {'probes': results, 'swaps': swap_results}
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
