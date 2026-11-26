"""Verify that the extended runs reproduce the original 200-encounter pilot."""
import argparse
import json
from pathlib import Path
from typing import Any

import torch


def same(first: Any, second: Any) -> bool:
    if type(first) is not type(second):
        return False
    if torch.is_tensor(first):
        return bool(torch.equal(first, second))
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(same(value, second[key]) for key, value in first.items())
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(same(a, b) for a, b in zip(first, second, strict=True))
    return bool(first == second)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--pilot', type=Path, default=Path('Build/racing/defender-patterns'))
    args = parser.parse_args()
    comparison = {}
    for label in ('dqn-824', 'drqn-824', 'dqn-825', 'drqn-825'):
        prior = json.loads((args.pilot / label / 'training.json').read_text())
        with (args.root / label / 'encounters.jsonl').open() as log:
            extension = [json.loads(next(log)) for _ in range(200)]
        differences = [i for i, (a, b) in enumerate(zip(prior['history'], extension, strict=True), 1)
                       if any(b[key] != value for key, value in a.items())]
        original = torch.load(args.pilot / label / 'checkpoint.pt', weights_only=True, map_location='cpu')
        checkpoint = torch.load(args.root / label / 'checkpoints/0200.pt', weights_only=True, map_location='cpu')
        comparison[label] = {'differing_iterations': differences, 'checkpoint_equal_tensorwise': same(original, checkpoint),
                             'pilot_total_reward': sum(row['outcome']['reward'] for row in prior['history']),
                             'new_total_reward': sum(row['reward'] for row in extension)}
    result = json.dumps(comparison, indent=2) + '\n'
    (args.root / 'pilot-200-comparison.json').write_text(result)
    print(result, end='')


if __name__ == '__main__':
    main()
