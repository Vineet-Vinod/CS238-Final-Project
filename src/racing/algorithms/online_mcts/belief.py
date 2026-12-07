import math

import numpy as np

from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, FloatArray, OpponentBelief
from racing.algorithms.online_mcts.options import OPPONENT_SWITCH_RATE
from racing.helpers.racing_dataclasses import Observation


def signed_distance(first: float, second: float, lap: float) -> float:
    return (first - second + lap / 2) % lap - lap / 2


def update_beliefs(
    bank: Bank, beliefs: dict[str, OpponentBelief], observation: Observation
) -> None:
    visible = {opponent.name for opponent in observation.opponents}
    for name in list(beliefs):
        if name not in visible:
            del beliefs[name]
    count, samples = bank.offsets.shape

    def line_offsets(station: float) -> FloatArray:
        coordinate = station % bank.policy.lap_length * samples / bank.policy.lap_length
        first = int(coordinate)
        weight = coordinate - first
        return np.asarray(
            bank.model_offsets[:, first] * (1 - weight) + bank.model_offsets[:, (first + 1) % samples] * weight,
            dtype=np.float64,
        )

    for opponent in observation.opponents:
        x, y = opponent.state.x, opponent.state.y
        station, lane = bank.project(x, y)
        offsets = line_offsets(station)
        previous = beliefs.get(opponent.name)
        if previous is None:
            belief = OpponentBelief(np.full(count, 1 / count), station, 0, lane, 0, observation.time, x, y)
            beliefs[opponent.name] = belief
        else:
            belief = previous
            dt = observation.time - belief.observed_at
            if dt <= 1e-6:
                continue
            measured_speed = min(120.0, math.hypot(x - belief.x, y - belief.y) / dt)
            nominal = float(np.dot(belief.probabilities, offsets - line_offsets(belief.station)))
            lane_rate = (lane - belief.lane) / dt
            measured_lateral = max(-4.0, min(4.0, lane_rate - nominal / dt))
            belief.observed_lane_rate = 0.3 * belief.observed_lane_rate + 0.7 * max(-12.0, min(12.0, lane_rate))
            belief.vx = 0.25 * belief.vx + 0.75 * (x - belief.x) / dt
            belief.vy = 0.25 * belief.vy + 0.75 * (y - belief.y) / dt
            acceleration = max(-30.0, min(12.0, (measured_speed - belief.speed) / dt))
            belief.acceleration = 0.6 * belief.acceleration + 0.4 * acceleration
            belief.speed = 0.25 * belief.speed + 0.75 * measured_speed
            belief.lateral_speed = 0.65 * belief.lateral_speed + 0.35 * measured_lateral
            mixing = 1 - math.exp(-OPPONENT_SWITCH_RATE * dt)
            belief.probabilities *= 1 - mixing
            belief.probabilities += mixing / count
            belief.station, belief.lane = station, lane
            belief.observed_at, belief.x, belief.y = observation.time, x, y
        likelihood = np.exp(-0.5 * ((offsets - lane) / 0.9) ** 2) + 1e-8
        belief.probabilities *= likelihood
        belief.probabilities /= np.sum(belief.probabilities)
