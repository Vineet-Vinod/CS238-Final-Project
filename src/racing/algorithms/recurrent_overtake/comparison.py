"""Compare completed, matched held-out runs; never infer a result from missing evidence."""
import argparse
import json
from pathlib import Path
from typing import Any

from racing.helpers.config import ROOT


def read_run(directory: Path, model: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = json.loads((directory / 'results.json').read_text())
    manifest = json.loads((directory.parent / 'scenarios.json').read_text())
    if report.get('policy') != model or not report.get('training'):
        raise ValueError(f'{model} evaluation lacks checkpoint training provenance')
    expected = manifest['evaluation']
    paths = sorted(directory.glob('episode-*.json'))
    if len(paths) != len(expected) or not expected:
        raise ValueError(f'{model} evaluation is incomplete or has extra episodes')
    episodes = [json.loads(p.read_text()) for p in paths]
    if [e['scenario'] for e in episodes] != expected:
        raise ValueError(f'{model} episode scenarios differ from its frozen manifest')
    if any(e['scenario']['seed'] in {s['seed'] for s in report['training']['scenarios']} for e in episodes):
        raise ValueError('Training and held-out evaluation seeds overlap')
    return report, episodes


def counts(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    return {'count': n, 'clean_passes': sum(e['clean_pass'] for e in episodes),
            'any_passes': sum(e['any_pass'] for e in episodes),
            'clean_pass_rate': sum(e['clean_pass'] for e in episodes) / max(1, n),
            'contact_rate': sum(e['contact'] for e in episodes) / max(1, n),
            'off_track_rate': sum(e['off_track'] for e in episodes) / max(1, n),
            'contacts': sum(e['contact'] for e in episodes), 'off_track': sum(e['off_track'] for e in episodes),
            'mean_relative_gain': sum(e['relative_gain'] for e in episodes) / max(1, n),
            'mean_seconds': sum(e['seconds'] for e in episodes) / max(1, n)}


def compare(dqn: Path, drqn: Path) -> dict[str, Any]:
    a, first = read_run(dqn, 'dqn')
    b, second = read_run(drqn, 'drqn')
    if [e['scenario'] for e in first] != [e['scenario'] for e in second]:
        raise ValueError('DQN and DRQN did not use identical held-out encounters')
    training = []
    for expected, report in (('dqn', a), ('drqn', b)):
        data = dict(report['training'])
        config = dict(data['config'])
        if config.pop('model') != expected:
            raise ValueError('Checkpoint model differs from evaluation label')
        data['config'] = config
        training.append(data)
    if training[0] != training[1]:
        raise ValueError('Training budget, seeds, features, controller or scenarios differ')
    paired = {'drqn_only_clean': sum(b['clean_pass'] and not a['clean_pass'] for a, b in zip(first, second)),
              'dqn_only_clean': sum(a['clean_pass'] and not b['clean_pass'] for a, b in zip(first, second))}
    return {'dqn': counts(first), 'drqn': counts(second), 'paired': paired,
            'by_defender': {kind: {
                'dqn': counts([e for e in first if e['scenario']['defender'] == kind]),
                'drqn': counts([e for e in second if e['scenario']['defender'] == kind])}
                for kind in ('hold', 'protect_left', 'protect_right', 'reactive')},
            'training_episodes_per_model': training[0]['episodes'],
            'training_seed': training[0]['config']['seed'],
            'limits': 'One matched training seed; descriptive evidence, not a statistical proof that memory helps.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dqn', required=True, type=Path, help='Directory containing DQN results.json')
    parser.add_argument('--drqn', required=True, type=Path, help='Directory containing DRQN results.json')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'Build')
    result = compare(args.dqn, args.drqn)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Matched DQN and DRQN evaluation', '',
             '| Policy | Encounters | Clean passes | Contacts | Off track | Mean seconds |',
             '|---|---:|---:|---:|---:|---:|']
    for model in ('dqn', 'drqn'):
        s = result[model]
        lines.append(f"| {model} | {s['count']} | {s['clean_passes']} | {s['contacts']} | "
                     f"{s['off_track']} | {s['mean_seconds']:.2f} |")
    paired = result['paired']
    lines.extend(['', (f"DRQN alone passed cleanly in {paired['drqn_only_clean']} paired encounters; "
                  f"DQN alone passed cleanly in {paired['dqn_only_clean']}."), '', result['limits'], '',
                  'Review the per-defender JSON counts and multi-lap results before interpreting a memory benefit.'])
    (args.output / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
