"""Online trajectory planning with position-only opponent observations."""

import math
from dataclasses import replace

import numpy as np
from pydantic import JsonValue

from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.belief import signed_distance, update_beliefs
from racing.algorithms.online_mcts.clearance import ClearanceGuard
from racing.algorithms.online_mcts.online_mcts_dataclasses import (
    Bank,
    Decision,
    FloatArray,
    OpponentBelief,
)
from racing.algorithms.online_mcts.options import (
    DECISION_SECONDS,
    DOWNFORCE_GAIN,
    LATERAL_ACCELERATION,
    LEADER_PACES,
    LEADER_SPEED_RAMP_SECONDS,
    MIN_LINE_CHANGE_SECONDS,
    PASS_CLEARANCE_M,
    Options,
)
from racing.algorithms.online_mcts.planner import NativePlanner
from racing.helpers.drivers import clamp
from racing.helpers.line import RacingLineDriver
from racing.helpers.racing_dataclasses import Action, Observation, PolicyContext


def blend(fraction: float) -> float:
    t = clamp(fraction)
    return clamp(t**3 * (10 + t * (-15 + 6 * t)))


class MCTSDriver(RacingLineDriver):
    def __init__(self, bank: Bank, options: Options, seed: int) -> None:
        plan = [
            (float(p[0]), float(p[1]), float(v))
            for p, v in zip(bank.positions[0], bank.speeds[0], strict=True)
        ]
        super().__init__(bank.policy, plan, bank.tuning)
        self.bank = bank
        self.line_count = len(bank.offsets)
        self.clearance = ClearanceGuard(bank)
        self.options = options
        self.seed = seed
        self.planner = NativePlanner(bank, options)
        self.beliefs: dict[str, OpponentBelief] = {}
        self.order: dict[str, int] = {}
        self.lead_started: dict[str, float] = {}
        self.pass_pending: dict[str, bool] = {}
        self.searches = 0
        self.source = 0
        self.target = self.source
        self.progress = 0.0
        self.last_station: float | None = None
        self.switch_start = 0.0
        self.line_hold_until = 0.0
        self.switch_length = 0.0
        self.switch_offset = (0.0, 0.0)
        self.switch_slope = (0.0, 0.0)
        self.brake_until = 0.0
        self.follow_traffic = False
        self.attack_until = 0.0
        self.pace_target = 1.0
        self.clear_order: dict[str, int] = {}
        self.next_decision = seed % 8 * DECISION_SECONDS / 8
        self.last_decision_time = -1.0
        self.decision: Decision | None = None
        self.speed_cap = options.normal_speed_kmh / 3.6
        self.traffic_limit = 200.0

    def switch_progress(self, station: float) -> float:
        if self.source == self.target:
            return 1.0
        distance = self.progress + signed_distance(
            station, self.last_station if self.last_station is not None else station, self.policy.lap_length
        )
        return (distance - self.switch_start) / self.switch_length

    def fraction(self, station: float) -> float:
        return blend(self.switch_progress(station))

    def path(self, station: float) -> tuple[float, float]:
        x, y, _ = self.line_sample(station)
        return self.clearance.point(station, x, y)

    def line_sample(self, station: float) -> tuple[float, float, float]:
        b = self.bank.sample(self.target, station)
        if self.source == self.target:
            return b
        a = self.bank.sample(self.source, station)
        progress = self.switch_progress(station)
        weight = blend(progress)
        speed = a[2] if weight == 0 else b[2] if weight == 1 else min(a[2], b[2])

        # The quintic correction preserves the start position and tangent and tapers to zero.
        slope_weight = progress * (1 - progress)**3 * (1 + 3 * progress) if 0 < progress < 1 else min(0, progress)
        tangent = self.switch_length * slope_weight
        x = b[0] + self.switch_offset[0] * (1 - weight) + self.switch_slope[0] * tangent
        y = b[1] + self.switch_offset[1] * (1 - weight) + self.switch_slope[1] * tangent
        return x, y, speed

    def sample(self, station: float) -> tuple[float, float, float]:
        x, y, speed = self.line_sample(station)
        weight = self.fraction(station)
        guarded_x, guarded_y = self.clearance.point(station, x, y)
        x, y = guarded_x, guarded_y
        if 0 < weight < 1 or self.clearance.spaces:
            span = 4.0
            if self.clearance.spaces:
                span = max(span, self.clearance.own_speed * 0.17)
            before, after = self.path(station - span), self.path(station + span)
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
        return x, y, min(target * self.pace, self.traffic_limit, self.clearance.speed_limit)

    def leader_speed_cap(self, elapsed: float) -> float:
        fraction = clamp(elapsed / LEADER_SPEED_RAMP_SECONDS)
        leader_cap = self.options.normal_speed_kmh
        chase_cap = self.options.boost_speed_kmh
        return (chase_cap + fraction * (leader_cap - chase_cap)) / 3.6

    def opponent_order(self, name: str, gap: float, time: float) -> int:
        order = self.order.get(name, -1 if gap > 0 else 1)
        if gap > 5:
            order = -1
        elif gap < -5:
            order = 1
        if self.order.get(name) != order:
            self.lead_started[name] = time
        self.order[name] = order
        return order

    def state(self, observation: Observation) -> tuple[FloatArray, FloatArray]:
        car = observation.ego
        state = np.zeros((1 + len(self.beliefs), self.planner.state_width))
        origin = car.station - (self.progress - self.switch_start)
        x, y = self.path(car.station)
        before, after = self.path(car.station - 4), self.path(car.station + 4)
        heading = math.atan2(after[1] - before[1], after[0] - before[0])
        heading_error = abs(math.atan2(math.sin(heading - car.heading), math.cos(heading - car.heading)))
        aligned = heading_error < 0.16
        state[0, :11] = (
            car.station,
            car.speed,
            car.lane,
            self.source,
            self.target,
            origin,
            self.switch_length,
            self.pace,
            max(0.0, self.attack_until - self.progress),
            self.pace_target,
            float(aligned and math.hypot(car.x - x, car.y - y) < 2.0),
        )
        state[0, 11:16] = (*self.switch_offset, *self.switch_slope, max(0.0, self.brake_until - observation.time))
        index = int(car.station % self.policy.lap_length * len(self.bank.segments) / self.policy.lap_length)
        tx, ty = self.bank.segments[index]
        state[0, 16] = (tx * car.vy - ty * car.vx) / math.hypot(tx, ty)
        state[0, 17] = float(self.follow_traffic)
        probabilities = np.zeros((max(1, len(self.beliefs)), self.line_count))
        state[0, 18:25] = car.x, car.y, car.vx, car.vy, car.heading, car.yaw_rate, car.brake
        poses = {other.name: other.state for other in observation.opponents}
        for index, (name, belief) in enumerate(self.beliefs.items(), start=1):
            gap = signed_distance(belief.station, car.station, self.policy.lap_length)
            order = self.opponent_order(name, gap, observation.time)
            pending = self.pass_pending.get(name, False)
            if order < 0:
                pending = True
            elif -gap >= PASS_CLEARANCE_M:
                pending = False
            self.pass_pending[name] = pending
            state[index, :11] = (
                car.station + gap,
                belief.speed,
                belief.lane,
                observation.time - self.lead_started[name],
                -1,
                0,
                0,
                belief.lateral_speed,
                order,
                float(pending),
                belief.acceleration,
            )
            state[index, 11] = belief.observed_lane_rate
            clear_order = self.clear_order.get(name, order)
            if abs(gap) >= PASS_CLEARANCE_M:
                clear_order = order
            self.clear_order[name] = clear_order
            state[index, -1] = clear_order
            probabilities[index - 1] = belief.probabilities
            pose = poses[name]
            state[index, 18:24] = pose.x, pose.y, pose.vx, pose.vy, pose.heading, pose.yaw_rate
        return state, probabilities

    def apply_decision(
        self, observation: Observation, state: FloatArray, probabilities: FloatArray, decision: Decision
    ) -> None:
        self.decision = decision
        self.searches += 1
        pace_choice = decision.action - self.line_count
        if decision.action == self.planner.brake_action:
            if len(state) == 2:
                self.follow_traffic = True
                self.attack_until = self.progress
            else:
                self.brake_until = observation.time + 0.35
        elif pace_choice >= 0:
            self.pace_target = LEADER_PACES[pace_choice]
            self.choose_line(observation, self.planner.continuation(state, probabilities))
        else:
            self.choose_line(observation, decision.action, decision.attack_distance)

    def choose_line(self, observation: Observation, target: int, attack_distance: float = 0) -> None:
        if target != self.target:
            station = observation.ego.station
            x, y, _ = self.line_sample(station)
            tx, ty, _ = self.bank.sample(target, station)
            before = self.line_sample(station - 1)
            after = self.line_sample(station + 1)
            target_before = self.bank.sample(target, station - 1)
            target_after = self.bank.sample(target, station + 1)
            self.switch_offset = (x - tx, y - ty)
            self.switch_slope = (
                (after[0] - before[0] - target_after[0] + target_before[0]) * 0.5,
                (after[1] - before[1] - target_after[1] + target_before[1]) * 0.5,
            )
            self.source = self.target
            speed = observation.ego.speed
            grip = LATERAL_ACCELERATION * self.policy.controller.lateral_safety
            reference = self.tuning["maxForwardSpeed"] / 17
            available = grip * (1 + DOWNFORCE_GAIN * (speed / reference)**2)
            minimum_duration = math.sqrt(5.77 * math.hypot(*self.switch_offset) / (0.65 * available))
            self.switch_length = max(8.0, speed * max(MIN_LINE_CHANGE_SECONDS, minimum_duration))
            self.target = target
            self.switch_start = self.progress
            self.line_hold_until = observation.time + 1.0
        if attack_distance > 0:
            self.attack_until = self.progress + attack_distance

    def decide(self, observation: Observation) -> None:
        update_beliefs(self.bank, self.beliefs, observation)
        state, probabilities = self.state(observation)
        self.last_decision_time = observation.time
        self.decision = None
        self.follow_traffic = False
        gaps = state[1:, 0] - state[0, 0]
        choosing_clear_line = len(gaps) == 1 and gaps[0] >= -6
        if (observation.time < self.line_hold_until and not choosing_clear_line
                and not self.holding_line_predicts_contact(state, probabilities)):
            return
        close = np.any(np.abs(gaps) <= 65)
        pace_search = len(gaps) == 1 and gaps[0] <= -12
        if len(state) == 2:
            pace_search = pace_search and not bool(state[1, 9])
        if not close and not pace_search:
            action = self.planner.continuation(state, probabilities)
            self.choose_line(observation, action)
            return
        decision = self.planner.search(state, probabilities, self.seed + self.searches * 104729)
        self.apply_decision(observation, state, probabilities, decision)

    def holding_line_predicts_contact(self, state: FloatArray, probabilities: FloatArray) -> bool:
        gaps = state[1:, 0] - state[0, 0]
        if not np.any(np.abs(gaps) < 45):
            return False
        steps = int(0.75 / DECISION_SECONDS)
        return self.planner.predicts_contact(state, probabilities, self.target, steps)

    def tracking_speed_limit(self, observation: Observation) -> float:
        car = observation.ego
        limit = 200.0
        x, y = self.path(car.station)
        index = int(
            car.station % self.policy.lap_length * self.bank.offsets.shape[1] / self.policy.lap_length
        )
        allowance = max(
            self.bank.tracking_errors[self.source, index], self.bank.tracking_errors[self.target, index]
        )
        excess = math.hypot(car.x - x, car.y - y) - allowance - 0.3
        if excess > 0:
            # A fixed line target avoids integrating another speed reduction every control tick.
            reference_speed = min(
                self.bank.sample(self.source, car.station)[2],
                self.bank.sample(self.target, car.station)[2],
                self.speed_cap,
            )
            limit = min(limit, max(10, reference_speed * self.pace - 6 * excess))
        return limit

    def update_progress(self, observation: Observation) -> None:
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
            self.decide(observation)
            self.next_decision = observation.time + DECISION_SECONDS
        return self.control(observation)

    def traffic_brake(self, observation: Observation) -> float:
        if len(observation.opponents) != 1:
            return 0.0
        car = observation.ego
        opponent = observation.opponents[0]
        other = opponent.state
        station, lane = self.bank.project(other.x, other.y)
        gap = signed_distance(station, car.station, self.policy.lap_length)
        if not 0 < gap < 40:
            return 0.0
        belief = self.beliefs.get(opponent.name)
        braking = min(0.0, belief.acceleration) if belief is not None else 0.0
        drift = belief.observed_lane_rate if belief is not None else 0.0
        closing = max(0.0, car.speed - other.speed)
        swept = self.planner.swept_brake(gap, car, other, car.brake, braking)
        preview = float(self.planner.traffic_preview(gap, closing, braking))
        if preview < 0:
            return swept
        _, current_path = self.bank.project(*self.path(car.station))
        _, future_path = self.bank.project(*self.path(car.station + car.speed * preview))
        measured = car.lane + (future_path - current_path) * min(1.0, preview / 0.35)
        difference = lane - car.lane
        predicted = lane + drift * min(0.35, preview) - measured
        brake = float(self.planner.traffic_brake(gap, closing, braking, preview, difference, predicted))
        if brake > car.brake and swept > 0:
            swept = self.planner.swept_brake(gap, car, other, brake, braking)
        return max(brake, swept)

    def control(self, observation: Observation) -> Action:
        car = observation.ego
        self.speed_cap = self.options.boost_speed_kmh / 3.6
        lead = -math.inf
        settling_pass = False
        leading = False
        if len(observation.opponents) == 1:
            other = observation.opponents[0]
            station, _ = self.bank.project(other.state.x, other.state.y)
            gap = signed_distance(station, car.station, self.policy.lap_length)
            leading = self.opponent_order(other.name, gap, observation.time) > 0
            if leading:
                self.speed_cap = self.leader_speed_cap(observation.time - self.lead_started[other.name])
            if self.progress >= self.attack_until:
                lead = -gap
                settling_pass = self.pass_pending.get(other.name, False)
        pace_threshold = -5 if leading else 12
        step = 0.08 * observation.dt
        if lead >= pace_threshold:
            pace_target = 1.0 if settling_pass else self.pace_target
            self.pace += clamp(pace_target - self.pace, -step, step)
        else:
            self.pace_target = 1.0
            self.pace = min(1.0, self.pace + step)
        self.traffic_limit = self.tracking_speed_limit(observation)
        if self.follow_traffic and len(observation.opponents) == 1:
            front = observation.opponents[0].state
            gap = signed_distance(front.station, car.station, self.policy.lap_length)
            if gap > 0:
                self.traffic_limit = min(self.traffic_limit, front.speed + max(0.0, (gap - 9) * 0.65))
        action = super().act(observation)
        brake = self.traffic_brake(observation)
        if brake > action.brake:
            action = replace(action, throttle=0, brake=brake)
        if observation.time < self.brake_until:
            action = replace(action, throttle=0, brake=max(action.brake, 0.55))
        return action


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> MCTSDriver:
    options = Options.model_validate(parameters)
    bank = build_bank(options.line.resolve(), context.data.resolve(), options.trajectories)
    return MCTSDriver(bank, options, context.seed)
