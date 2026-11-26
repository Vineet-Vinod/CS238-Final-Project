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


def test_target_boundary_resets_both_recurrent_states_and_splits_replay() -> None:
    from dataclasses import replace

    from racing.algorithms.recurrent_overtake.encounters import choose_tactic
    from racing.algorithms.recurrent_overtake.learning import Network, split_replay

    with torch.random.fork_rng():
        torch.manual_seed(37)
        network = Network(TrainingConfig())
    first, second = Policy(network, 1), Policy(network, 2)
    mask = (True, True, False, False)
    first([1.0] * 22, mask)
    assert first.hidden is not None and second.hidden is None
    choose_tactic(first, [0.0] * 22, mask, reset=True)
    second([0.0] * 22, mask)
    assert first.hidden is not None and second.hidden is not None
    assert all(torch.equal(a, b) for a, b in zip(first.hidden, second.hidden, strict=True))

    case = Scenario(238, 100, 30, .7, 'hold', seconds=2)
    a, b, *_ = run_encounter(case, baseline('follow', 238)).transitions
    a, b = replace(a, next_reset=True), replace(b, reset=True)
    assert split_replay([a, b]) == [[a], [b]]
    learn = Learner(TrainingConfig(batch=1, updates_per_episode=1))
    episode = run_encounter(case, baseline('follow', 238))
    episode.transitions = [a, b]
    assert math.isfinite(learn.learn(episode)[0])
