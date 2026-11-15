"""Training invariants; install PyTorch to execute these tests."""
import math
from pathlib import Path
from typing import Literal

import pytest

torch = pytest.importorskip('torch')

from racing.algorithms.recurrent_overtake.encounters import Scenario, baseline, run_encounter
from racing.algorithms.recurrent_overtake.learning import (
    Learner,
    Policy,
    TrainingConfig,
    load_policy,
    targets,
)


def test_masks_and_terminal_targets() -> None:
    actual = targets(torch.tensor([2., 2.]), torch.tensor([2., 2.]), torch.tensor([False, True]),
                     torch.tensor([[1., 1000., 3., 0.], [1., 1000., 3., 0.]]),
                     torch.tensor([[True, False, True, False], [True, False, True, False]]))
    assert actual.tolist() == pytest.approx([2 + 0.99 ** 2 * 3, 2])


@pytest.mark.parametrize('model', ['dqn', 'drqn'])
def test_training_changes_weights_and_checkpoint_roundtrip(model: Literal["dqn", "drqn"], tmp_path: Path) -> None:
    config = TrainingConfig(model=model, batch=2, updates_per_episode=2)
    learner = Learner(config)
    episode = run_encounter(Scenario(238, 100, 30, .7, 'hold', seconds=2), baseline('follow', 238))
    before = {name: value.clone() for name, value in learner.network.state_dict().items()}
    losses = learner.learn(episode)
    assert losses and all(math.isfinite(loss) for loss in losses)
    assert any(not torch.equal(before[name], value) for name, value in learner.network.state_dict().items())
    path = tmp_path / 'checkpoint.pt'
    learner.save(path, [], 1)
    original = Policy(learner.network, 1)
    restored = load_policy(path, 1)
    for transition in episode.transitions:
        chosen = restored(transition.observation, transition.mask)
        assert original(transition.observation, transition.mask) == chosen
        assert transition.mask[chosen]


def test_checkpoint_rejects_controller_from_older_revision(tmp_path: Path) -> None:
    learner = Learner(TrainingConfig())
    path = tmp_path / 'checkpoint.pt'
    learner.save(path, [], 0)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['controller'].pop('version')
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='controller'):
        load_policy(path)
