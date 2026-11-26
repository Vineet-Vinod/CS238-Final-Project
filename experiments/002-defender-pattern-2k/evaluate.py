"""Evaluate saved checkpoints on the original pattern pilot's frozen scenarios."""
import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from racing.algorithms.recurrent_overtake.__main__ import write_json
from racing.algorithms.recurrent_overtake.encounters import baseline
from racing.algorithms.recurrent_overtake.learning import load_policy
from racing.algorithms.recurrent_overtake.pattern_study import ScoredPolicy, end, forced, pair
from racing.algorithms.recurrent_overtake.patterns import Pattern, run_pattern
from racing.helpers.config import ROOT

SEEDS = (824, 825)
ITERATIONS = (200, 500, 1000, 2000)


def best_actions(forced: list[dict[str, Any]]) -> list[int]:
    feasible = [row for row in forced if row['requested'] == row['action']]
    best = max(row['reward'] for row in feasible)
    return [int(row['action']) for row in feasible if abs(row['reward'] - best) < 1e-8]


def paired_cases(cases: list[dict[str, Any]]) -> dict[int, tuple[int, int]]:
    grouped: dict[int, dict[bool, dict[str, Any]]] = defaultdict(dict)
    for row in cases:
        pattern = row['case']
        grouped[pattern['instance']][pattern['closes']] = row
    pairs = {}
    for instance, halves in grouped.items():
        opened, closed = halves[False], halves[True]
        if (all(a >= 2 for a in opened['best_actions'])
                and all(a < 2 for a in closed['best_actions'])):
            pairs[instance] = opened['case']['seed'], closed['case']['seed']
    return pairs


def summarize(cases: list[dict[str, Any]], outcomes: dict[int, dict[str, Any]]) -> dict[str, Any]:
    pairs = paired_cases(cases)
    if not pairs:
        raise ValueError('No pairs with opposite forced choices')
    correct = sum(outcomes[opened]['action'] >= 2 and outcomes[closed]['action'] < 2
                  for opened, closed in pairs.values())
    return {'paired_correct': correct, 'paired_total': len(pairs), 'paired_accuracy': correct / len(pairs),
            'encounters': len(cases), 'closing_cases': sum(row['case']['closes'] for row in cases),
            'clean_passes': sum(outcome['clean_pass'] for outcome in outcomes.values()),
            'closing_attempts': sum(row['case']['closes'] and outcomes[row['case']['seed']]['action'] >= 2
                                    for row in cases),
            'contacts': sum(outcome['contact'] for outcome in outcomes.values()),
            'off_track': sum(outcome['off_track'] for outcome in outcomes.values()),
            'mean_reward': sum(outcome['reward'] for outcome in outcomes.values()) / len(cases)}


def load_cases(manifest: dict[str, Any], pilot: Path, split: str) -> list[dict[str, Any]]:
    if split == 'development':
        audit = json.loads((pilot / 'forced_development.json').read_text())
        rows = [{'case': asdict(pattern), 'forced': entry[key]}
                for entry in audit if entry['qualified']
                for pattern, key in zip(pair(Pattern(**entry['pair'])), ('open', 'closing'), strict=True)]
        expected = manifest['train']
    else:
        expected = manifest['evaluation']
        rows = [json.loads((pilot / 'evaluation' / f"{case['seed']}.json").read_text()) for case in expected]
    if [row['case'] for row in rows] != expected:
        raise ValueError('Forced-action evidence does not match the frozen manifest')
    for row in rows:
        row['best_actions'] = best_actions(row['forced'])
    return rows


def evaluate(root: Path, pilot: Path, iteration: int, split: str, fresh_manifest: Path | None = None) -> None:
    output = root / 'evaluation' / split / f'{iteration:04d}'
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root / 'scenarios.json').read_text())
    if fresh_manifest is not None:
        fresh = json.loads(fresh_manifest.read_text())
        seen = {row['seed'] for key in ('train', 'evaluation') for row in manifest[key]}
        fresh_seeds = {row['seed'] for row in fresh}
        if seen & fresh_seeds or len(fresh) != len(fresh_seeds):
            raise ValueError('Fresh cases must have new, unique scenario seeds')
        cases = []
        for case in fresh:
            _, oracle = forced(Pattern(**case))
            cases.append({'case': case, 'forced': oracle, 'best_actions': best_actions(oracle)})
        write_json(output / 'forced_cases.json', cases)
    else:
        cases = load_cases(manifest, pilot, split)
    write_json(output / 'forced_pairs.json', paired_cases(cases))
    results = {}
    pilot_results = {}
    measured: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for seed in SEEDS:
        dqn = load_policy(root / f'dqn-{seed}' / 'checkpoints' / f'{iteration:04d}.pt')
        drqn = load_policy(root / f'drqn-{seed}' / 'checkpoints' / f'{iteration:04d}.pt')
        for model, loaded in (('dqn', dqn), ('drqn', drqn)):
            if (loaded.network.model != model or loaded.training['config']['seed'] != seed
                    or loaded.training['episodes'] != iteration or loaded.training['scenarios'] != manifest['train']):
                raise ValueError('Checkpoint does not match its label or the frozen manifest')
        for case in cases:
            pattern = Pattern(**case['case'])
            traces = {}
            for name, policy, zero in (('dqn', dqn, False), ('drqn', drqn, False), ('reset', drqn, True)):
                label = f'{name}-{seed}'
                scored = ScoredPolicy(policy, zero)
                outcome = end(run_pattern(pattern, scored))
                # Match each simulated outcome to its deterministic forced-action counterpart.
                forced_row = case['forced'][outcome['action']]
                if any(value != forced_row[key] for key, value in outcome.items() if key != 'mask'):
                    raise RuntimeError(f'{label} differs from forced replay for case {pattern.seed}')
                if tuple(outcome['mask']) != tuple(forced_row['mask']):
                    raise RuntimeError(f'Action mask changed for case {pattern.seed}')
                measured[label][pattern.seed] = outcome
                traces[name] = [(decision['observation'], decision['mask']) for decision in scored.rows]
                write_json(output / label / f'{pattern.seed}.json',
                           {'case': case['case'], 'best_actions': case['best_actions'],
                            'outcome': outcome, 'decisions': scored.rows})
            if traces['drqn'] != traces['reset']:
                raise RuntimeError(f'DRQN ablations reached different inputs for case {pattern.seed}')
    if split != 'development':
        measured['handcoded'] = {case['case']['seed']:
                                end(run_pattern(Pattern(**case['case']),
                                                baseline('handcoded', case['case']['seed']))) for case in cases}
    if split == 'evaluation':
        for label in measured:
            pilot_results[label] = summarize(cases, {row['case']['seed']:
                                                     row[label] if label == 'handcoded' else row[label]['outcome']
                                                     for row in cases})
    for label, outcomes in measured.items():
        results[label] = summarize(cases, outcomes)
    write_json(output / 'summary.json', {'split': split, 'iteration': iteration, 'results': results,
                                         'pilot_200': pilot_results})
    print(f'{split} checkpoint {iteration}: {len(paired_cases(cases))} eligible pairs', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--pilot', type=Path, default=ROOT / 'Build/racing/defender-patterns')
    parser.add_argument('--split', choices=('development', 'evaluation', 'fresh'), default='development')
    parser.add_argument('--fresh-manifest', type=Path)
    parser.add_argument('--iteration', type=int, choices=ITERATIONS, nargs='+', required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.relative_to(ROOT / 'Build')
    if (args.split == 'fresh') != (args.fresh_manifest is not None):
        parser.error('--fresh-manifest is required only for the fresh split')
    for iteration in args.iteration:
        evaluate(root, args.pilot, iteration, args.split, args.fresh_manifest)


if __name__ == '__main__':
    main()
