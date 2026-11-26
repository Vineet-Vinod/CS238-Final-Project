"""Measure what changes when a trained DRQN forgets its encounter history."""
import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from racing.algorithms.recurrent_overtake.__main__ import write_json
from racing.algorithms.recurrent_overtake.encounters import Episode, Scenario, run_encounter
from racing.algorithms.recurrent_overtake.learning import Policy, load_policy
from racing.helpers.config import ROOT

PolicyChoices = list[tuple[int, int]]


def rollout(scenario: Scenario, carried: Policy, carry: bool) -> tuple[Episode, PolicyChoices]:
    # Both policies evaluate the very same observation and valid-action mask at each decision.
    carried.hidden = None
    reset = Policy(carried.network, scenario.seed)
    choices: PolicyChoices = []

    class Selector:
        def reset_memory(self) -> None:
            carried.reset_memory()
            reset.reset_memory()

        def __call__(self, observation: list[float], mask: tuple[bool, bool, bool, bool]) -> int:
            reset.reset_memory()
            ranks = carried(observation, mask), reset(observation, mask)
            choices.append(ranks)
            return ranks[0 if carry else 1]

    episode = run_encounter(scenario, Selector())
    return episode, choices


def decision_counts(episode: Episode, choices: PolicyChoices) -> dict[str, int]:
    counts = {'forced': 0, 'multiple_valid': 0, 'tactic_changed': 0,
                  'wait_pass_eligible': 0, 'wait_to_pass': 0, 'pass_to_wait': 0,
                  'both_sides_valid': 0, 'both_choose_pass': 0, 'left_right_changed': 0}
    for transition, (carried, reset) in zip(episode.transitions, choices, strict=True):
        mask = transition.mask
        if not mask[carried] or not mask[reset]:
            raise RuntimeError('A policy selected a masked tactic')
        if sum(mask) == 1:
            counts['forced'] += 1
            continue
        counts['multiple_valid'] += 1
        counts['tactic_changed'] += carried != reset
        if any(mask[:2]) and any(mask[2:]):
            counts['wait_pass_eligible'] += 1
            counts['wait_to_pass'] += reset < 2 <= carried
            counts['pass_to_wait'] += carried < 2 <= reset
        if all(mask[2:]):
            counts['both_sides_valid'] += 1
            if carried >= 2 and reset >= 2:
                counts['both_choose_pass'] += 1
                counts['left_right_changed'] += carried != reset
    return counts


def validate_pair(carried: Episode, reset: Episode, choices: PolicyChoices) -> None:
    if not carried.transitions or not reset.transitions:
        raise RuntimeError(f'Warmup failed for scenario {carried.scenario.seed}')
    # Trajectories must remain identical up to and including the input to the first changed decision.
    for index, (first, second) in enumerate(zip(carried.transitions, reset.transitions)):
        if first.observation != second.observation or first.mask != second.mask:
            raise RuntimeError(f'Paired rollouts diverged before making different choices at decision {index}')
        if first.action != second.action:
            if choices[index] != (first.action, second.action):
                raise RuntimeError('Executed tactics differ from the two scored tactics at first divergence')
            return
        if first != second:
            raise RuntimeError('Same decision produced different transitions')
    if carried != reset:
        raise RuntimeError('Rollouts with identical choices had different outcomes')


def main() -> None:
    default_root = ROOT / 'Build/racing/controller-v2'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-root', type=Path, default=default_root)
    parser.add_argument('--manifest', type=Path, default=default_root / 'scenarios.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output: Path = args.output.resolve()
    output.relative_to(ROOT / 'Build')
    output.mkdir(parents=True, exist_ok=False)

    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    development = [(split, Scenario(**entry))
                   for split in ('development_hold', 'development') for entry in manifest[split]]
    dev_seeds = {scenario.seed for _, scenario in development}
    if not development or len(dev_seeds) != len(development) or dev_seeds & {
            entry['seed'] for entry in manifest['evaluation']}:
        raise ValueError('Expected distinct development cases with no held-out seed overlap')
    write_json(output / 'scenarios.json', [
        {'split': split, **asdict(scenario)} for split, scenario in development])

    sources = tuple(Path(__file__).parent / name for name in ('__init__.py', 'opponents.py', 'encounters.py',
                                                             'learning.py'))

    def fingerprints() -> dict[str, str]:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}

    before = fingerprints()
    report = {'controller_sha256': before, 'manifest_sha256': sha256(manifest_bytes).hexdigest(), 'seeds': {}}
    results = {}
    for seed, directory in ((824, 'pilot-drqn-200'), (825, 'pilot-drqn-seed825-200')):
        checkpoint = args.checkpoint_root / directory / 'checkpoint.pt'
        checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
        policy = load_policy(checkpoint)
        if policy.network.model != 'drqn' or policy.training['config']['seed'] != seed:
            raise RuntimeError(f'Expected DRQN checkpoint for seed {seed}')
        totals: dict[str, dict[str, int]] = {'carried': {}, 'reset': {}}
        paired = {event: {'both': 0, 'carried_only': 0, 'reset_only': 0, 'neither': 0}
                  for event in ('clean_pass', 'contact', 'off_track')}
        for split, scenario in development:
            first, first_choices = rollout(scenario, policy, carry=True)
            second, second_choices = rollout(scenario, policy, carry=False)
            validate_pair(first, second, first_choices)
            for mode, episode, choices in (('carried', first, first_choices),
                                           ('reset', second, second_choices)):
                counts = decision_counts(episode, choices)
                for key, count in counts.items():
                    totals[mode][key] = totals[mode].get(key, 0) + count
                write_json(output / str(seed) / mode / f'{scenario.seed}.json',
                           {'split': split, 'episode': asdict(episode), 'choices': choices, 'counts': counts})
            for event, counts in paired.items():
                a, b = getattr(first, event), getattr(second, event)
                key = 'both' if a and b else 'carried_only' if a else 'reset_only' if b else 'neither'
                counts[key] += 1
        if sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
            raise RuntimeError('Checkpoint changed during the study')
        results[str(seed)] = {'checkpoint_sha256': checkpoint_hash, 'encounters': len(development),
                              'decisions_by_rollout': totals, 'paired_outcomes': paired}
        print(f'{seed} {json.dumps(results[str(seed)])}', flush=True)
    if fingerprints() != before:
        raise RuntimeError('Controller or policy code changed during the study')
    report['seeds'] = results
    write_json(output / 'summary.json', report)


if __name__ == '__main__':
    main()
