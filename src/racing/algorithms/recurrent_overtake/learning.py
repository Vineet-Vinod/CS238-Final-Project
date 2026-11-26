"""Matched DQN/DRQN with episode replay, recurrent burn-in and masked targets.

PyTorch is optional: only training and checkpoint inference import this module.
"""
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn

from racing.algorithms.recurrent_overtake import TACTICS, Settings
from racing.algorithms.recurrent_overtake.encounters import GAMMA, Episode, Transition

Hidden = tuple[Tensor, Tensor] | None

# Retain the controller metadata stored by existing checkpoints.
REFERENCE_METADATA = {**asdict(Settings()), 'version': 2, 'commitment_seconds': 1.5}
CONTROLLER_METADATA = {**asdict(Settings()), 'version': 3}


@dataclass(frozen=True)
class TrainingConfig:
    model: Literal['dqn', 'drqn'] = 'drqn'
    seed: int = 238
    hidden: int = 64
    learning_rate: float = 0.0003
    replay_episodes: int = 256
    burn_in: int = 4
    window: int = 8
    batch: int = 8
    updates_per_episode: int = 8
    target_interval: int = 100
    full_history: bool = False
    decision_loss_weight: float | None = None

    def __post_init__(self) -> None:
        if self.decision_loss_weight is not None and not 0 <= self.decision_loss_weight <= 1:
            raise ValueError('Decision loss weight must be between 0 and 1')


class Network(nn.Module):
    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()
        self.model = config.model
        self.encoder = nn.Sequential(nn.Linear(22, config.hidden), nn.ReLU())
        self.recurrent = nn.LSTM(config.hidden, config.hidden, batch_first=True) if config.model == 'drqn' else None
        self.head = nn.Linear(config.hidden, 4)

    def forward(self, observations: Tensor, hidden: Hidden = None) -> tuple[Tensor, Hidden]:
        values = self.encoder(observations)
        if self.recurrent is not None:
            values, hidden = self.recurrent(values, hidden)
        return self.head(values), hidden


def masked_max(q: Tensor, mask: Tensor) -> Tensor:
    if not bool(mask.any(dim=-1).all()):
        raise ValueError('Every state must have a valid tactic')
    return q.masked_fill(~mask, -torch.inf).max(dim=-1).values


def targets(rewards: Tensor, durations: Tensor, terminal: Tensor, next_q: Tensor, masks: Tensor) -> Tensor:
    continuation = masked_max(next_q, masks)
    return rewards + torch.where(terminal, 0.0, GAMMA ** durations * continuation)


def tactic_loss(prediction: Tensor, expected: Tensor, segment: Sequence[Transition],
                decision_weight: float | None) -> Tensor:
    if decision_weight is not None:
        choices = [any(t.mask[:2]) and any(t.mask[2:]) for t in segment]
        if any(choices) and not all(choices):
            mask = torch.tensor(choices, dtype=torch.bool, device=prediction.device)
            per_step = nn.functional.smooth_l1_loss(prediction, expected, reduction='none')
            return decision_weight * per_step[mask].mean() + (1 - decision_weight) * per_step[~mask].mean()
    return nn.functional.smooth_l1_loss(prediction, expected)


class Policy:
    def __init__(self, network: Network, seed: int, epsilon: float = 0.0) -> None:
        self.network = network
        self.rng = random.Random(seed)
        self.epsilon = epsilon
        self.hidden: Hidden = None
        self.counts = [0] * 4
        self.training: dict[str, Any] = {}
        self.last_q: tuple[float, ...] = ()

    def reset_memory(self) -> None:
        self.hidden = None

    def __call__(self, observation: list[float], mask: tuple[bool, bool, bool, bool]) -> int:
        valid = [i for i, allowed in enumerate(mask) if allowed]
        if not valid:
            raise ValueError('No valid actions')
        with torch.no_grad():
            q, self.hidden = self.network(torch.tensor([[observation]], dtype=torch.float32), self.hidden)
        self.last_q = tuple(float(value) for value in q[0, 0])
        if self.rng.random() < self.epsilon:
            action = self.rng.choice(valid)
        else:
            action = max(valid, key=self.last_q.__getitem__)
        self.counts[action] += 1
        return action


class Learner:
    def __init__(self, config: TrainingConfig) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(config.seed)
        self.config = config
        self.network = Network(config)
        self.target = Network(config)
        self.target.load_state_dict(self.network.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate)
        self.replay: deque[list[Transition]] = deque(maxlen=config.replay_episodes)
        self.rng = random.Random(config.seed)
        self.updates = 0

    def update(self) -> float:
        if not self.replay:
            raise ValueError('Replay is empty')
        losses = []
        for _ in range(self.config.batch):
            episode = self.rng.choice(self.replay)
            start = 0 if self.config.full_history else self.rng.randrange(len(episode))
            begin = max(0, start - self.config.burn_in)
            stop = min(len(episode), start + self.config.window)
            # Prefix burn-in has no gradient and never crosses episode boundaries.
            prefix = episode[begin:start]
            hidden: Hidden = None
            target_hidden: Hidden = None
            if prefix:
                burn = torch.tensor([[t.observation for t in prefix]], dtype=torch.float32)
                with torch.no_grad():
                    _, hidden = self.network(burn)
                    _, target_hidden = self.target(burn)
            segment = episode[start:stop]
            states = [t.observation for t in segment] + [segment[-1].next_observation]
            x = torch.tensor([states], dtype=torch.float32)
            q, _ = self.network(x, hidden)
            actions = torch.tensor([t.action for t in segment], dtype=torch.long)
            prediction = q[0, :-1].gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                next_values, _ = self.target(x, target_hidden)
                next_q = next_values[0, 1:]
                if segment[-1].next_reset and not segment[-1].terminal:
                    fresh, _ = self.target(x[:, -1:])
                    next_q[-1] = fresh[0, 0]
                expected = targets(torch.tensor([t.reward for t in segment]),
                                   torch.tensor([t.duration for t in segment]),
                                   torch.tensor([t.terminal for t in segment]), next_q,
                                   torch.tensor([t.next_mask for t in segment], dtype=torch.bool))
            losses.append(tactic_loss(prediction, expected, segment, self.config.decision_loss_weight))
        loss = torch.stack(losses).mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite training loss')
        self.optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]  # PyTorch exposes an untyped backward method.
        nn.utils.clip_grad_norm_(self.network.parameters(), 10)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_interval == 0:
            self.target.load_state_dict(self.network.state_dict())
        return float(loss.detach())

    def learn(self, episode: Episode) -> list[float]:
        if not episode.transitions:
            return []
        self.replay.extend(split_replay(episode.transitions))
        return [self.update() for _ in range(self.config.updates_per_episode)]

    def save(self, path: Path, scenarios: Sequence[dict[str, object]], episodes: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        config = asdict(self.config)
        if self.config.decision_loss_weight is None:
            del config['decision_loss_weight']
        torch.save({'version': 1, 'config': config, 'network': self.network.state_dict(),
                    'target': self.target.state_dict(), 'optimizer': self.optimizer.state_dict(),
                    'updates': self.updates, 'episodes': episodes, 'scenarios': list(scenarios),
                    'actions': TACTICS, 'feature_encoding': 'physical-scales-v1-22',
                    'controller': CONTROLLER_METADATA, 'gamma': GAMMA}, temporary)
        temporary.replace(path)


def split_replay(transitions: list[Transition]) -> list[list[Transition]]:
    boundaries = [0, *(i for i, t in enumerate(transitions) if i and t.reset), len(transitions)]
    return [transitions[left:right] for left, right in pairwise(boundaries) if left < right]


def load_policy(path: Path, seed: int = 0) -> Policy:
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['version'] != 1 or tuple(checkpoint['actions']) != TACTICS:
        raise ValueError('Unsupported checkpoint schema')
    if checkpoint['feature_encoding'] != 'physical-scales-v1-22':
        raise ValueError('Unsupported feature encoding')
    if checkpoint['controller'] not in (CONTROLLER_METADATA, REFERENCE_METADATA) or checkpoint['gamma'] != GAMMA:
        raise ValueError('Checkpoint controller or discount differs from this implementation')
    network = Network(TrainingConfig(**checkpoint['config']))
    network.load_state_dict(checkpoint['network'])
    network.eval()
    policy = Policy(network, seed)
    policy.training = {key: checkpoint[key] for key in
                       ('config', 'episodes', 'scenarios', 'controller', 'gamma', 'feature_encoding', 'actions')}
    return policy
