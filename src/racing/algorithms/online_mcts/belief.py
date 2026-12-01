import math

import numpy as np

from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, OpponentBelief
from racing.helpers.racing_dataclasses import Observation


def signed_distance(first: float, second: float, lap: float) -> float:
    return (first - second + lap / 2) % lap - lap / 2


def update_beliefs(
    bank: Bank, beliefs: dict[str, OpponentBelief], observation: Observation, switch_rate: float = 0.15
) -> None:
    visible = {opponent.name for opponent in observation.opponents}
    for name in list(beliefs):
        if name not in visible:
            del beliefs[name]
    count, samples = bank.offsets.shape
    for opponent in observation.opponents:
        x, y = opponent.state.x, opponent.state.y
        station, lane = bank.project(x, y)
        previous = beliefs.get(opponent.name)
        if previous is None:
            belief = OpponentBelief(np.full(count, 1 / count), station, 0, lane, 0, observation.time, x, y)
            beliefs[opponent.name] = belief
        else:
            belief = previous
            dt = observation.time - belief.observed_at
            if dt <= 1e-6:
                continue
            movement = signed_distance(station, belief.station, bank.policy.lap_length)
            measured_speed = max(0.0, min(120.0, movement / dt))
            coordinate = (belief.station % bank.policy.lap_length) * samples / bank.policy.lap_length
            prior_index = int(coordinate)
            prior_weight = coordinate - prior_index
            prior = (
                bank.model_offsets[:, prior_index] * (1 - prior_weight)
                + bank.model_offsets[:, (prior_index + 1) % samples] * prior_weight
            )
            next_coordinate = (station % bank.policy.lap_length) * samples / bank.policy.lap_length
            next_index = int(next_coordinate)
            next_weight = next_coordinate - next_index
            future = (
                bank.model_offsets[:, next_index] * (1 - next_weight)
                + bank.model_offsets[:, (next_index + 1) % samples] * next_weight
            )
            nominal = float(np.dot(belief.probabilities, future - prior))
            measured_lateral = max(-4.0, min(4.0, (lane - belief.lane - nominal) / dt))
            belief.vx = 0.25 * belief.vx + 0.75 * (x - belief.x) / dt
            belief.vy = 0.25 * belief.vy + 0.75 * (y - belief.y) / dt
            belief.speed = 0.25 * belief.speed + 0.75 * measured_speed
            belief.lateral_speed = 0.65 * belief.lateral_speed + 0.35 * measured_lateral
            mixing = 1 - math.exp(-switch_rate * dt)
            belief.probabilities *= 1 - mixing
            belief.probabilities += mixing / count
            belief.station, belief.lane = station, lane
            belief.observed_at, belief.x, belief.y = observation.time, x, y
        coordinate = (station % bank.policy.lap_length) * samples / bank.policy.lap_length
        first = int(coordinate)
        weight = coordinate - first
        alternatives = (
            bank.model_offsets[:, first] * (1 - weight)
            + bank.model_offsets[:, (first + 1) % samples] * weight
        )
        likelihood = np.exp(-0.5 * ((alternatives - lane) / 0.9) ** 2) + 1e-8
        belief.probabilities *= likelihood
        belief.probabilities /= np.sum(belief.probabilities)
