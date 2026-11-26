"""Plot the recorded rewards and paired decision accuracy for experiment 002."""
import argparse
import json
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

SEEDS = (824, 825)
ITERATIONS = (200, 500, 1000, 2000)
STYLES = {
    'dqn': {'label': 'DQN', 'color': '#225A9C', 'linestyle': '-', 'marker': 'o'},
    'drqn': {'label': 'DRQN', 'color': '#AC4520', 'linestyle': '-', 'marker': '^'},
    'reset': {'label': 'DRQN, zero state', 'color': '#AC4520', 'linestyle': '--', 'marker': 's',
              'markerfacecolor': 'white'},
}


def save(figure, output: Path, name: str) -> None:
    for extension in ('png', 'pdf'):
        figure.savefig(output / f'{name}.{extension}', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(figure)


def training_plot(root: Path, output: Path, rolling: bool) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharex=True, sharey=True, layout='constrained')
    for seed, ax in zip(SEEDS, axes):
        for model in ('dqn', 'drqn'):
            history = json.loads((root / f'{model}-{seed}' / 'training.json').read_text())['history']
            if [row['iteration'] for row in history] != list(range(1, 2001)):
                raise ValueError(f'Incomplete encounter log for {model}-{seed}')
            total = list(accumulate((row['reward'] for row in history), initial=0.0))
            if rolling:
                x = range(100, len(total))
                y = [(total[i] - total[i - 100]) / 100 for i in x]
            else:
                x = range(len(total))
                y = total
            style = STYLES[model]
            ax.plot(x, y, color=style['color'], label=style['label'], linewidth=1.55, alpha=.95)
        ax.axvline(200, color='#68737c', linestyle=':', linewidth=1)
        ax.axhline(0, color='#b7bec3', linewidth=.7)
        ax.set(title=f'Seed {seed}', xlabel='Training iteration (encounters)', xlim=(0, 2000))
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('Mean reward per encounter' if rolling else 'Cumulative encounter reward')
    axes[0].legend(loc='best', frameon=False)
    title = 'Training reward, 100-encounter rolling mean' if rolling else 'Cumulative training reward'
    figure.suptitle(title + '\nDotted line marks the 200-encounter pilot budget', fontsize=13)
    save(figure, output, 'rolling-reward' if rolling else 'cumulative-reward')


def accuracy_plot(root: Path, output: Path) -> None:
    results = [json.loads((root / 'evaluation' / 'development' / f'{step:04d}' / 'summary.json').read_text())
               for step in ITERATIONS]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True, layout='constrained')
    for seed, ax in zip(SEEDS, axes):
        all_zero = True
        for model, style in STYLES.items():
            y = [report['results'][f'{model}-{seed}']['paired_accuracy'] for report in results]
            all_zero &= not any(y)
            ax.plot(ITERATIONS, y, **style, linewidth=1.65, markersize=6, clip_on=False)
        if all_zero:
            ax.text(.5, .12, 'All three curves overlap at 0%', transform=ax.transAxes,
                    ha='center', color='#505963', fontsize=10)
        ax.set(title=f'Seed {seed}', xlabel='Checkpoint iteration (encounters)', xticks=ITERATIONS, ylim=(-.025, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('Paired decision accuracy')
    axes[0].legend(loc='upper left', frameon=False)
    count = results[0]['results']['dqn-824']['paired_total']
    figure.suptitle(f'Defender cue recognition\n{count} fixed development pairs with opposite forced choices', fontsize=13)
    save(figure, output, 'paired-accuracy')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    training_plot(args.root, args.output, rolling=False)
    training_plot(args.root, args.output, rolling=True)
    accuracy_plot(args.root, args.output)


if __name__ == '__main__':
    main()
