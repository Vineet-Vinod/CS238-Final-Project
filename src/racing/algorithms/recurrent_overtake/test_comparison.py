"""Reject comparisons that could attribute scenario/budget differences to memory."""
import json
from pathlib import Path

import pytest

from racing.algorithms.recurrent_overtake.comparison import compare


def fixture_run(root: Path, model: str, seed: int = 7, budget: int = 200) -> Path:
    directory = root / model
    directory.mkdir(parents=True)
    scenario = {'seed': seed, 'station': 100, 'defender': 'hold'}
    (root / 'scenarios.json').write_text(json.dumps({'evaluation': [scenario]}))
    report = {'policy': model, 'training': {'config': {'model': model, 'seed': 238},
                                          'episodes': budget, 'scenarios': [{'seed': 1}]}}
    (directory / 'results.json').write_text(json.dumps(report))
    episode = {'scenario': scenario, 'clean_pass': model == 'drqn', 'any_pass': model == 'drqn',
               'contact': False, 'off_track': False, 'relative_gain': 1., 'seconds': 2.}
    (directory / 'episode-000.json').write_text(json.dumps(episode))
    return directory


def test_paired_comparison_uses_episode_outcomes(tmp_path: Path) -> None:
    first = fixture_run(tmp_path / 'first', 'dqn')
    second = fixture_run(tmp_path / 'second', 'drqn')
    result = compare(first, second)
    assert result['paired'] == {'drqn_only_clean': 1, 'dqn_only_clean': 0}
    assert result['dqn']['clean_passes'] == 0
    assert result['drqn']['clean_passes'] == 1


@pytest.mark.parametrize('difference', ['scenario', 'budget', 'missing'])
def test_reject_unmatched_evaluations(tmp_path: Path, difference: str) -> None:
    first = fixture_run(tmp_path / 'first', 'dqn')
    second = fixture_run(tmp_path / 'second', 'drqn', seed=8 if difference == 'scenario' else 7,
                         budget=201 if difference == 'budget' else 200)
    if difference == 'missing':
        (second / 'episode-000.json').unlink()
    with pytest.raises(ValueError):
        compare(first, second)
