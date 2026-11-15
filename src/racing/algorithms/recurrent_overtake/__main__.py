"""Reproducible scenario, baseline, training and held-out evaluation commands."""
import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from racing.algorithms.recurrent_overtake.encounters import (
    Episode,
    Scenario,
    Selector,
    baseline,
    manifest,
    run_encounter,
)
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.session import run_session


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def summary(episodes: list[Episode]) -> dict[str, object]:
    count = len(episodes)
    return {'count': count, 'clean_passes': sum(e.clean_pass for e in episodes),
            'any_passes': sum(e.any_pass for e in episodes), 'contacts': sum(e.contact for e in episodes),
            'off_track': sum(e.off_track for e in episodes),
            'clean_pass_rate': sum(e.clean_pass for e in episodes) / max(1, count),
            'any_pass_rate': sum(e.any_pass for e in episodes) / max(1, count),
            'contact_rate': sum(e.contact for e in episodes) / max(1, count),
            'off_track_rate': sum(e.off_track for e in episodes) / max(1, count),
            'failures_to_pass': sum(not e.clean_pass for e in episodes),
            'mean_relative_gain': sum(e.relative_gain for e in episodes) / max(1, count),
            'mean_seconds': sum(e.seconds for e in episodes) / max(1, count),
            'simulator_steps': sum(e.steps for e in episodes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('manifest', 'baseline', 'train', 'evaluate', 'race'))
    parser.add_argument('--output', type=Path, default=ROOT / 'Build/racing/recurrent_overtake/pilot')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--count', type=int, default=24)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--seed', type=int, default=238)
    parser.add_argument('--model', choices=('dqn', 'drqn'), default='drqn')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--policy', choices=('follow', 'random', 'handcoded'), default='handcoded')
    parser.add_argument('--racers', type=int, default=3)
    parser.add_argument('--laps', type=int, default=3)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'Build')
    if args.episodes < 1 or args.count < 1:
        parser.error('episodes and count must be positive')
    if args.command == 'race':
        drivers = tuple(DriverConfig(
            name=f'car-{index + 1}',
            algorithm='racing.algorithms.recurrent_overtake.inference:make_driver',
            parameters={'checkpoint': str(args.checkpoint)} if args.checkpoint else {'policy': args.policy})
            for index in range(args.racers))
        result = run_session(RaceConfig(racers=drivers, laps=args.laps, seed=args.seed,
                                       output=args.output, fail_on_invalid=True))
        print(result.model_dump_json(indent=2))
        return
    if args.manifest:
        raw = json.loads(args.manifest.read_text())
        scenarios = {key: [Scenario(**s) for s in values] for key, values in raw.items()}
    else:
        scenarios = manifest(args.seed, args.count)
    if 'train' not in scenarios or 'evaluation' not in scenarios:
        parser.error('manifest must have train and evaluation splits')
    if not scenarios['train'] or not scenarios['evaluation']:
        parser.error('scenario splits must be nonempty')
    if {s.seed for s in scenarios['train']} & {s.seed for s in scenarios['evaluation']}:
        parser.error('training and evaluation seeds overlap')
    if any(s.defender == 'reactive' for s in scenarios['train']):
        parser.error('reactive is reserved for evaluation')
    args.output.mkdir(parents=True, exist_ok=True)
    scenario_path = args.output / 'scenarios.json'
    frozen = {key: [asdict(s) for s in values] for key, values in scenarios.items()}
    if scenario_path.exists() and json.loads(scenario_path.read_text()) != frozen:
        parser.error('output already contains a different scenario manifest')
    write_json(scenario_path, frozen)
    if args.command == 'manifest':
        print(scenario_path)
        return
    started = time.monotonic()
    if args.command == 'train':
        if (args.output / 'checkpoint.pt').exists():
            parser.error('training output already contains a checkpoint; choose a fresh directory')
        from racing.algorithms.recurrent_overtake.learning import Learner, Policy, TrainingConfig

        learner = Learner(TrainingConfig(model=args.model, seed=args.seed))
        logs = []
        training = scenarios['train']
        for index in range(args.episodes):
            scenario = training[index % len(training)]
            # Same schedule and budget for both models; one quarter hold-only curriculum.
            phase = 'hold' if index < args.episodes // 4 else 'mixed'
            if phase == 'hold':
                scenario = replace(scenario, defender='hold', pace=0.6, gap=15.0)
            epsilon = max(0.05, 1.0 - index / max(1, args.episodes * 0.8))
            policy = Policy(learner.network, args.seed + index, epsilon)
            episode = run_encounter(scenario, policy)
            losses = learner.learn(episode)
            logs.append({'episode': index, 'phase': phase, 'epsilon': epsilon, 'losses': losses,
                         'actions': policy.counts, 'scenario': asdict(scenario),
                         'summary': summary([episode])})
            write_json(args.output / 'training.json', {'config': asdict(learner.config), 'episodes': logs,
                                                     'wall_seconds': time.monotonic() - started})
            learner.save(args.output / 'checkpoint.pt', frozen['train'], index + 1)
            print(f'{args.model} episode={index + 1} phase={phase} clean={episode.clean_pass} '
                  f'loss={sum(losses) / max(1, len(losses)):.5f}', flush=True)
        return
    episodes = []
    label = args.policy if args.command == 'baseline' else args.model
    selector: Selector
    provenance: dict[str, Any] = {}
    for index, scenario in enumerate(scenarios['evaluation']):
        if args.command == 'evaluate':
            if args.checkpoint is None:
                parser.error('evaluate requires --checkpoint')
            from racing.algorithms.recurrent_overtake.learning import load_policy

            loaded = load_policy(args.checkpoint, scenario.seed)
            if loaded.network.model != args.model:
                parser.error('--model differs from checkpoint model')
            provenance = loaded.training
            selector = loaded
        else:
            selector = baseline(args.policy, scenario.seed)
        episode = run_encounter(scenario, selector)
        episodes.append(episode)
        write_json(args.output / label / f'episode-{index:03d}.json', asdict(episode))
        print(f'{label} {index + 1}/{len(scenarios["evaluation"])} '
              f'clean={episode.clean_pass} contact={episode.contact} off_track={episode.off_track}', flush=True)
    report = {'policy': label, 'training': provenance, 'summary': summary(episodes),
              'by_defender': {kind: summary([e for e in episodes if e.scenario.defender == kind])
                              for kind in ('hold', 'protect_left', 'protect_right', 'reactive')},
              'wall_seconds': time.monotonic() - started}
    write_json(args.output / label / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
