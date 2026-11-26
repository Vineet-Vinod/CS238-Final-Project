"""Freeze, train and evaluate the Silverstone defender-pattern task."""
import argparse
import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

from racing.algorithms.recurrent_overtake import TACTICS
from racing.algorithms.recurrent_overtake.__main__ import summary, write_json
from racing.algorithms.recurrent_overtake.encounters import Episode, Selector, baseline
from racing.algorithms.recurrent_overtake.learning import Learner, Policy, TrainingConfig, load_policy
from racing.algorithms.recurrent_overtake.patterns import Pattern, run_pattern
from racing.helpers.config import ROOT

# Development calibration around two usable passing zones. Each generated pair changes the
# cue and defender response while sharing every other parameter.
ANCHORS = (
    (5419.146, 16.428, .685, 2, 18, 2.821, 1.922, 1.088, .181),
    (5458.631, 19.165, .681, 2, 16, 2.332, 2.104, 1.081, .240),
    (5459.258, 26.322, .629, 2, 17, 2.204, 2.305, 1.397, .274),
    (5448.794, 17.911, .678, 2, 17, 2.978, 2.096, 1.114, .260),
    (933.709, 25.584, .622, 3, 17, 2.603, 2.146, 1.365, .162),
    (935.615, 24.144, .627, 3, 18, 2.512, 2.092, 1.102, .391),
)


def candidates(start: int, count: int, seed: int) -> list[Pattern]:
    rng = random.Random(seed)
    patterns = []
    for i in range(count):
        station, gap, pace, side, gate, cue, length, size, closing = ANCHORS[i % len(ANCHORS)]
        patterns.append(Pattern(start + 2 * i, start + i, station + rng.uniform(-1.5, 1.5),
                                gap + rng.uniform(-.4, .4), pace + rng.uniform(-.002, .002),
                                side, False, cue + rng.uniform(-.2, .2), length + rng.uniform(-.12, .12),
                                size + rng.uniform(-.15, .15), gate, closing + rng.uniform(-.07, .07)))
    return patterns


def pair(pattern: Pattern) -> tuple[Pattern, Pattern]:
    return pattern, replace(pattern, closes=True, seed=pattern.seed + 1)


def force(tactic: int) -> Selector:
    def choose(observation: list[float], mask: tuple[bool, bool, bool, bool]) -> int:
        return tactic if mask[tactic] else 0
    return choose


def end(episode: Episode) -> dict[str, Any]:
    transition = episode.transitions[-1]
    return {'action': transition.action, 'mask': transition.mask, 'reward': transition.reward,
            'clean_pass': episode.clean_pass, 'contact': episode.contact, 'off_track': episode.off_track,
            'aborts': episode.aborts, 'failure': episode.failure, 'seconds': episode.seconds,
            'observation': transition.observation}


def forced(pattern: Pattern) -> tuple[list[Episode], list[dict[str, Any]]]:
    episodes = [run_pattern(pattern, force(action)) for action in range(len(TACTICS))]
    return episodes, [dict(end(episode), requested=action) for action, episode in enumerate(episodes)]


def freeze(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    accepted: list[Pattern] = []
    audit = []
    delays = []
    for candidate in candidates(740000, 30, 616):
        open_pattern, closing_pattern = pair(candidate)
        opened, open_rows = forced(open_pattern)
        closed, close_rows = forced(closing_pattern)
        first, second = opened[0].transitions[-1], closed[0].transitions[-1]
        delta = max(abs(a - b) for a, b in zip(first.observation, second.observation, strict=True))
        cue_window = range(int(candidate.cue_start * 2),
                           min(candidate.decision, round((candidate.cue_start + candidate.cue_length + .8) * 2)))
        cue_samples = [(abs(opened[0].transitions[i].observation[6] - closed[0].transitions[i].observation[6]), i)
                       for i in cue_window if i < min(len(opened[0].transitions), len(closed[0].transitions))]
        cue, cue_index = max(cue_samples, default=(0.0, 0))
        side = candidate.side
        valid = (len(opened[0].transitions) == len(closed[0].transitions) == candidate.decision + 1
                 and first.mask == second.mask and first.mask[0] and first.mask[side] and sum(first.mask) == 3
                 and opened[side].clean_pass and not closed[side].clean_pass
                 and not closed[0].contact and not closed[0].off_track
                 and open_rows[side]['reward'] > max(row['reward'] for row in open_rows[:2])
                 and close_rows[side]['reward'] < min(row['reward'] for row in close_rows[:2])
                 and delta <= .03 and cue >= .05)
        delay = candidate.decision - cue_index
        audit.append({'pair': asdict(candidate), 'qualified': valid, 'peak_cue_decision': cue_index,
                      'cue_delta_metres': 10 * cue, 'delay_decisions': delay, 'observation_delta_max': delta,
                      'open': open_rows, 'closing': close_rows})
        if valid:
            accepted.extend(pair(candidate))
            delays.append(delay)
    write_json(output / 'forced_development.json', audit)
    if len(delays) < 6:
        raise RuntimeError(f'Only {len(delays)} qualified development pairs. Revise scenarios before training.')
    # A separate RNG stream generates evaluation instances. None are screened here.
    evaluation = [p for candidate in candidates(750000, 24, 892) for p in pair(candidate)]
    write_json(output / 'scenarios.json',
               {'train': [asdict(p) for p in accepted], 'evaluation': [asdict(p) for p in evaluation],
                'qualified_pairs': len(delays), 'cue_delay_decisions': [min(delays), max(delays)],
                'replay_window': max(p.decision + 1 for p in accepted)})
    print(f'Qualified {len(delays)}/30 development pairs. Cue delay {min(delays)}–{max(delays)} decisions.', flush=True)


def train(manifest: dict[str, Any], output: Path, model: Literal['dqn', 'drqn'], seed: int,
          count: int, exploration_episodes: int | None = None, save_at: tuple[int, ...] = (),
          decision_loss_weight: float | None = None) -> None:
    exploration_episodes = count if exploration_episodes is None else exploration_episodes
    if count < 1 or exploration_episodes < 1 or any(not 1 <= step <= count for step in save_at):
        raise ValueError('Encounter budgets and checkpoint iterations must be positive and in range')
    output.mkdir(parents=True, exist_ok=False)
    training = [Pattern(**row) for row in manifest['train']]
    learner = Learner(TrainingConfig(model=model, seed=seed, window=manifest['replay_window'],
                                     burn_in=0, full_history=True, decision_loss_weight=decision_loss_weight))
    order = random.Random(seed)
    history = []
    simulator_steps = 0
    started = time.monotonic()
    with (output / 'encounters.jsonl').open('w', buffering=1) as log:
        for index in range(count):
            if index % len(training) == 0:
                order.shuffle(training)
            pattern = training[index % len(training)]
            epsilon = max(.12, 1 - index / max(1, exploration_episodes * .8))
            policy = Policy(learner.network, seed + index, epsilon)
            episode = run_pattern(pattern, policy)
            losses = learner.learn(episode)
            simulator_steps += episode.steps
            iteration = index + 1
            row = {'iteration': iteration, 'pattern': asdict(pattern), 'epsilon': epsilon, 'outcome': end(episode),
                   'reward': sum(transition.reward for transition in episode.transitions),
                   'steps': episode.steps, 'losses': losses}
            history.append(row)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            if iteration in save_at:
                checkpoint = output / 'checkpoints' / f'{iteration:04d}.pt'
                learner.save(checkpoint, manifest['train'], iteration)
                write_json(checkpoint.with_suffix('.json'), {'encounters': iteration,
                           'simulator_steps': simulator_steps, 'optimizer_updates': learner.updates,
                           'wall_seconds': time.monotonic() - started})
            if iteration % 50 == 0:
                print(f'{model} {seed} completed {iteration}/{count}', flush=True)
    learner.save(output / 'checkpoint.pt', manifest['train'], count)
    write_json(output / 'training.json', {'config': asdict(learner.config), 'encounters': count,
               'exploration_episodes': exploration_episodes,
               'simulator_steps': simulator_steps, 'optimizer_updates': learner.updates,
               'wall_seconds': time.monotonic() - started, 'history': history})


class ScoredPolicy:
    def __init__(self, policy: Policy, zero: bool = False) -> None:
        self.policy = policy
        self.zero = zero
        self.rows: list[dict[str, Any]] = []
        self.reset_memory()

    def reset_memory(self) -> None:
        self.policy.reset_memory()

    def __call__(self, observation: list[float], mask: tuple[bool, bool, bool, bool]) -> int:
        if self.zero:
            self.reset_memory()
        action = self.policy(observation, mask)
        self.rows.append({'observation': observation, 'mask': mask, 'action': action, 'q': self.policy.last_q})
        return action


def evaluate(manifest: dict[str, Any], root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    cases = [Pattern(**row) for row in manifest['evaluation']]
    totals: dict[str, list[Episode]] = {}
    audit: dict[str, dict[str, Any]] = {}
    dqn = {seed: load_policy(root / f'dqn-{seed}/checkpoint.pt') for seed in (824, 825)}
    drqn = {seed: load_policy(root / f'drqn-{seed}/checkpoint.pt') for seed in (824, 825)}
    for case in cases:
        _, oracle = forced(case)
        best = max(row['reward'] for row in oracle if row['action'] == row['requested'])
        true_actions = {row['action'] for row in oracle if row['action'] == row['requested']
                        and abs(row['reward'] - best) < 1e-8}
        row: dict[str, Any] = {'case': asdict(case), 'forced': oracle, 'best_actions': sorted(true_actions)}
        handcoded = run_pattern(case, baseline('handcoded', case.seed))
        totals.setdefault('handcoded', []).append(handcoded)
        row['handcoded'] = end(handcoded)
        for seed in (824, 825):
            feedforward = ScoredPolicy(dqn[seed])
            carried = ScoredPolicy(drqn[seed])
            carried_episode = run_pattern(case, carried)
            reset = ScoredPolicy(drqn[seed], zero=True)
            reset_episode = run_pattern(case, reset)
            for label, episode, scored in (
                (f'dqn-{seed}', run_pattern(case, feedforward), feedforward),
                (f'drqn-{seed}', carried_episode, carried),
                (f'reset-{seed}', reset_episode, reset),
            ):
                totals.setdefault(label, []).append(episode)
                row[label] = {'outcome': end(episode), 'decisions': scored.rows}
            if carried.rows[-1]['observation'] != reset.rows[-1]['observation'] or (
                    carried.rows[-1]['mask'] != reset.rows[-1]['mask']):
                raise RuntimeError('Paired policies reached the decision with different inputs')
        write_json(output / f'{case.seed}.json', row)
        audit[str(case.seed)] = row

    result = {label: {'all': summary(outcomes),
                      'open': summary([e for case, e in zip(cases, outcomes, strict=True) if not case.closes]),
                      'closing': summary([e for case, e in zip(cases, outcomes, strict=True) if case.closes])}
              for label, outcomes in totals.items()}
    memory = {}
    for seed in (824, 825):
        stats = {'eligible': 0, 'wait_to_pass': 0, 'pass_to_wait': 0, 'changed_to_best': 0,
                 'changed_from_best': 0, 'clean_carried_only': 0, 'clean_reset_only': 0}
        for row in audit.values():
            a, b = (row[f'{mode}-{seed}']['outcome'] for mode in ('drqn', 'reset'))
            stats['clean_carried_only'] += a['clean_pass'] and not b['clean_pass']
            stats['clean_reset_only'] += b['clean_pass'] and not a['clean_pass']
            if not any(a['mask'][:2]) or not any(a['mask'][2:]):
                continue
            stats['eligible'] += 1
            if (a['action'] >= 2) != (b['action'] >= 2):
                stats['wait_to_pass'] += a['action'] >= 2
                stats['pass_to_wait'] += a['action'] < 2
                stats['changed_to_best'] += a['action'] in row['best_actions']
                stats['changed_from_best'] += b['action'] in row['best_actions']
        memory[str(seed)] = stats
    write_json(output / 'summary.json', {'outcomes': result, 'memory': memory})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'train', 'evaluate'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--model', choices=('dqn', 'drqn'), default='drqn')
    parser.add_argument('--seed', type=int, default=824)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--exploration-episodes', type=int, help='Budget used to compute epsilon decay')
    parser.add_argument('--save-at', type=int, nargs='+', default=(), help='Checkpoint after these iterations')
    parser.add_argument('--decision-loss-weight', type=float, help='Loss share for pass-or-wait choices')
    args = parser.parse_args()
    root = args.root.resolve()
    root.relative_to(ROOT / 'Build')
    if args.command == 'freeze':
        freeze(root)
        return
    manifest = json.loads((root / 'scenarios.json').read_text())
    if args.command == 'train':
        train(manifest, root / f'{args.model}-{args.seed}', args.model, args.seed, args.episodes,
              args.exploration_episodes, tuple(args.save_at), args.decision_loss_weight)
    else:
        evaluate(manifest, root, root / 'evaluation')


if __name__ == '__main__':
    main()
