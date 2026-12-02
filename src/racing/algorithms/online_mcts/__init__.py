"""Online trajectory planning with position-only opponent observations."""

import math
from dataclasses import replace

import numpy as np
from pydantic import JsonValue

from racing.algorithms.discrete_trajectories import blend
from racing.algorithms.discrete_trajectories.bank import DOWNFORCE_GAIN, LATERAL_ACCELERATION
from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.belief import signed_distance, update_beliefs
from racing.algorithms.online_mcts.clearance import ClearanceGuard
from racing.algorithms.online_mcts.online_mcts_dataclasses import (
    Bank,
    Decision,
    FloatArray,
    OpponentBelief,
    Statistics,
)
from racing.algorithms.online_mcts.options import Options
from racing.algorithms.online_mcts.planner import NativePlanner
from racing.helpers.drivers import clamp
from racing.helpers.line import RacingLineDriver
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext


class MCTSDriver(RacingLineDriver):
    def __init__(self, bank: Bank, options: Options, seed: int) -> None:
        plan = [
            (float(p[0]), float(p[1]), float(v))
            for p, v in zip(bank.positions[0], bank.speeds[0], strict=True)
        ]
        super().__init__(bank.policy, plan, bank.tuning)
        self.bank = bank
        self.clearance = ClearanceGuard(bank)
        self.options = options
        self.seed = seed
        self.planner = NativePlanner(bank, options)
        self.beliefs: dict[str, OpponentBelief] = {}
        self.order: dict[str, int] = {}
        self.stats = Statistics()
        self.source = options.initial_line
        self.target = self.source
        self.mode = 0
        self.progress = 0.0
        self.last_station: float | None = None
        self.switch_start = 0.0
        self.switch_length = 0.0
        self.next_decision = 0.0 if options.synchronized else seed % 8 * options.decision_seconds / 8
        self.last_decision_time = -1.0
        self.decision: Decision | None = None
        self.prediction: FloatArray | None = None
        self.predicted_names: tuple[str, ...] = ()
        self.model_error = (0.0, 0.0, 0.0)
        self.speed_cap = options.normal_speed_kmh / 3.6
        self.traffic_limit = 200.0
        self.collision_limit = 200.0
        self.tracking_excess = 0.0
        self.last_action = Action(0, 0, 0)
        self.braking_speeds = np.linspace(0, 120, 481)
        ratio = np.clip(
            self.braking_speeds * 17 / self.tuning["maxForwardSpeed"] / self.tuning["brakeFullEffectSpeed"],
            0,
            1,
        )
        fade = ratio**2 * (3 - 2 * ratio)
        scale = (
            self.tuning["brakeLowSpeedScale"]
            + (1 - self.tuning["brakeLowSpeedScale"]) * fade ** self.tuning["brakeSpeedCurveExponent"]
        )
        density = self.braking_speeds / (
            self.tuning["brakeDeceleration"] / 17 * self.policy.controller.braking_safety * scale
        )
        self.braking_distances = np.concatenate(
            (np.zeros(1), np.cumsum((density[:-1] + density[1:]) * 0.125))
        )

    def fraction(self, station: float) -> float:
        if self.source == self.target:
            return 1.0
        distance = self.progress + signed_distance(
            station, self.last_station if self.last_station is not None else station, self.policy.lap_length
        )
        return blend((distance - self.switch_start) / self.switch_length)

    def path(self, station: float) -> tuple[float, float]:
        a = self.bank.sample(self.source, station)
        b = a if self.source == self.target else self.bank.sample(self.target, station)
        weight = self.fraction(station)
        return self.clearance.point(station, a[0] + (b[0] - a[0]) * weight, a[1] + (b[1] - a[1]) * weight)

    def sample(self, station: float) -> tuple[float, float, float]:
        a = self.bank.sample(self.source, station)
        b = a if self.source == self.target else self.bank.sample(self.target, station)
        weight = self.fraction(station)
        x = a[0] + (b[0] - a[0]) * weight
        y = a[1] + (b[1] - a[1]) * weight
        x, y = self.clearance.point(station, x, y)
        speed = a[2] if weight == 0 else b[2] if weight == 1 else min(a[2], b[2])
        if 0 < weight < 1 or self.clearance.spaces:
            before, after = self.path(station - 4), self.path(station + 4)
            ax, ay = x - before[0], y - before[1]
            bx, by = after[0] - x, after[1] - y
            curve = (
                2
                * abs(ax * by - ay * bx)
                / max(0.001, math.hypot(ax, ay) * math.hypot(bx, by) * math.hypot(ax + bx, ay + by))
            )
            grip = LATERAL_ACCELERATION * self.policy.controller.lateral_safety
            denominator = curve - grip * DOWNFORCE_GAIN / (self.tuning["maxForwardSpeed"] / 17) ** 2
            if denominator > 0.00001:
                index = int(
                    station % self.policy.lap_length * len(self.policy.nodes) / self.policy.lap_length
                )
                speed = min(speed, math.sqrt(grip / denominator) * self.policy.nodes[index].speed_scale)
        target = min(speed, self.speed_cap)
        if self.mode == 0:
            target = max(0, target - self.options.normal_speed_penalty_kmh / 3.6)
        return x, y, min(target, self.traffic_limit, self.clearance.speed_limit)

    def eligible(self, observation: Observation) -> bool:
        for opponent in observation.opponents:
            station, _ = self.bank.project(opponent.state.x, opponent.state.y)
            gap = signed_distance(station, observation.ego.station, self.policy.lap_length)
            if 0 < gap <= self.options.boost_distance_m:
                return True
        return False

    def state(self, observation: Observation) -> tuple[FloatArray, FloatArray]:
        car = observation.ego
        state = np.zeros((1 + len(self.beliefs), 11))
        origin = car.station - (self.progress - self.switch_start)
        x, y = self.path(car.station)
        before, after = self.path(car.station - 4), self.path(car.station + 4)
        heading = math.atan2(after[1] - before[1], after[0] - before[0])
        aligned = abs(math.atan2(math.sin(heading - car.heading), math.cos(heading - car.heading))) < 0.08
        state[0] = (
            car.station,
            car.speed,
            car.lane,
            self.source,
            self.target,
            origin,
            self.switch_length,
            0,
            0,
            self.mode,
            float(aligned and math.hypot(car.x - x, car.y - y) < 1 and not self.clearance.spaces),
        )
        probabilities = np.zeros((max(1, len(self.beliefs)), self.options.trajectories))
        for index, (name, belief) in enumerate(self.beliefs.items(), start=1):
            gap = signed_distance(belief.station, car.station, self.policy.lap_length)
            order = self.order.get(name, -1 if gap > 0 else 1)
            if gap > 5:
                order = -1
            elif gap < -5:
                order = 1
            self.order[name] = order
            state[index] = (
                car.station + gap,
                belief.speed,
                belief.lane,
                -1,
                -1,
                0,
                0,
                belief.lateral_speed,
                order,
                0,
                0,
            )
            probabilities[index - 1] = belief.probabilities
        return state, probabilities

    def decision_state(self, observation: Observation) -> tuple[FloatArray, FloatArray]:
        update_beliefs(self.bank, self.beliefs, observation)
        if self.prediction is not None:
            station_error = abs(
                signed_distance(observation.ego.station, float(self.prediction[0]), self.policy.lap_length)
            )
            speed_error = abs(observation.ego.speed - float(self.prediction[1]))
            opponent_error = max(
                (
                    abs(
                        signed_distance(
                            self.beliefs[name].station,
                            float(self.prediction[(index + 1) * 3]),
                            self.policy.lap_length,
                        )
                    )
                    for index, name in enumerate(self.predicted_names)
                    if name in self.beliefs
                ),
                default=0.0,
            )
            self.model_error = (station_error, speed_error, opponent_error)
        return self.state(observation)

    def apply_decision(
        self, observation: Observation, state: FloatArray, probabilities: FloatArray, decision: Decision
    ) -> None:
        self.decision = decision
        intents = np.zeros(len(state), dtype=np.int64)
        if len(self.beliefs):
            intents[1:] = np.argmax(probabilities, axis=1)
        self.prediction = self.planner.predict(state, intents, decision.action)
        self.predicted_names = tuple(self.beliefs)
        self.last_decision_time = observation.time
        self.stats.decisions += 1
        self.stats.iterations += decision.iterations
        self.stats.maximum_seconds = max(self.stats.maximum_seconds, decision.seconds)
        self.stats.maximum_nodes = max(self.stats.maximum_nodes, decision.nodes)
        self.stats.maximum_depth = max(self.stats.maximum_depth, decision.depth)
        target = decision.action % self.options.trajectories
        self.mode = decision.action // self.options.trajectories
        if target != self.target:
            self.target = target
            self.switch_start = self.progress
            self.switch_length = max(60.0, observation.ego.speed * 2)
            self.stats.switches += 1
        if self.mode:
            self.stats.boost_decisions += 1

    def decide(self, observation: Observation) -> None:
        state, probabilities = self.decision_state(observation)
        decision = self.planner.search(state, probabilities, self.seed + self.stats.decisions * 104729)
        self.apply_decision(observation, state, probabilities, decision)

    def following_speed(self, observation: Observation) -> float:
        car = observation.ego
        limit = 200.0
        for opponent in observation.opponents:
            belief = self.beliefs.get(opponent.name)
            if belief is None:
                continue
            station, lane = self.bank.project(opponent.state.x, opponent.state.y)
            gap = signed_distance(station, car.station, self.policy.lap_length)
            dx, dy = opponent.state.x - car.x, opponent.state.y - car.y
            if dx * dx + dy * dy < 900:
                gap = dx * math.cos(car.heading) + dy * math.sin(car.heading)
            if not 0 < gap < 120:
                continue
            coordinates = (
                np.array([car.station, station])
                % self.policy.lap_length
                * self.bank.offsets.shape[1]
                / self.policy.lap_length
            )
            first = coordinates.astype(np.int64)
            weights = coordinates - first
            modeled_lanes = (
                self.bank.model_offsets[:, first] * (1 - weights)
                + self.bank.model_offsets[:, (first + 1) % self.bank.offsets.shape[1]] * weights
            )
            relative = modeled_lanes[:, 0] - modeled_lanes[:, 1]
            blocking = float(np.sum(belief.probabilities * (np.abs(lane + relative - car.lane) < 2.9)))
            nx, ny = -math.sin(car.heading), math.cos(car.heading)
            lateral = (opponent.state.x - car.x) * nx + (opponent.state.y - car.y) * ny
            lateral_rate = (belief.vx - car.vx) * nx + (belief.vy - car.vy) * ny
            future = lateral + lateral_rate
            converging = lateral * future <= 0 or min(abs(lateral), abs(future)) < 2.9
            if blocking < 0.18 and not converging:
                continue
            clearance = max(0, gap - 6.5)
            stopping = float(np.interp(belief.speed, self.braking_speeds, self.braking_distances))
            safe = float(
                np.interp(
                    clearance + stopping,
                    self.braking_distances + 0.2 * self.braking_speeds,
                    self.braking_speeds,
                )
            )
            limit = min(limit, safe)
        self.collision_limit = limit
        x, y = self.path(car.station)
        index = int(
            car.station % self.policy.lap_length * self.bank.offsets.shape[1] / self.policy.lap_length
        )
        allowance = max(
            self.bank.tracking_errors[self.source, index], self.bank.tracking_errors[self.target, index]
        )
        excess = math.hypot(car.x - x, car.y - y) - allowance - 0.3
        self.tracking_excess = excess
        if excess > 0:
            # A fixed line target avoids integrating another speed reduction every control tick.
            reference_speed = min(
                self.bank.sample(self.source, car.station)[2],
                self.bank.sample(self.target, car.station)[2],
                self.speed_cap,
            )
            if self.mode == 0:
                reference_speed = max(0, reference_speed - self.options.normal_speed_penalty_kmh / 3.6)
            limit = min(limit, max(10, reference_speed - 6 * excess))
            self.stats.recovery_seconds += observation.dt
        return limit

    def update_progress(self, observation: Observation) -> None:
        if self.options.side_clearance:
            self.clearance.update(observation, self.beliefs)
        car = observation.ego
        if self.last_station is None:
            self.progress = car.station
        else:
            self.progress += signed_distance(car.station, self.last_station, self.policy.lap_length)
        self.last_station = car.station
        if self.source != self.target and self.progress >= self.switch_start + self.switch_length:
            self.source = self.target

    def act(self, observation: Observation) -> Action:
        self.update_progress(observation)
        if observation.time + 1e-7 >= self.next_decision:
            if self.options.planning:
                self.decide(observation)
            else:
                update_beliefs(self.bank, self.beliefs, observation)
                self.mode = int(self.eligible(observation))
            self.next_decision = observation.time + self.options.decision_seconds
        return self.control(observation)

    def control(self, observation: Observation) -> Action:
        car = observation.ego
        self.mode = int(self.eligible(observation))
        desired_cap = self.options.boost_speed_kmh if self.mode else self.options.normal_speed_kmh
        self.speed_cap = desired_cap / 3.6
        self.traffic_limit = self.following_speed(observation)
        action = super().act(observation)
        excess = car.speed - self.collision_limit
        if excess > 0.5:
            action = replace(action, throttle=0, brake=max(action.brake, clamp(excess / 2)))
            self.stats.shield_seconds += observation.dt
        self.last_action = action
        return action


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> MCTSDriver:
    options = Options.model_validate(parameters)
    return MCTSDriver(
        build_bank(options.line.resolve(), context.data.resolve(), options.trajectories),
        options,
        context.seed,
    )
