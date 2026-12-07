"""Reserve a corridor while another car overlaps or is about to draw alongside."""

import math

from racing.algorithms.online_mcts.belief import signed_distance
from racing.algorithms.online_mcts.online_mcts_dataclasses import Bank, OpponentBelief, SideSpace
from racing.helpers.racing_dataclasses import Observation

PASS_RELEASE_START_M = 6.0
PASS_RELEASE_END_M = 12.0


class ClearanceGuard:
    def __init__(self, bank: Bank) -> None:
        self.bank = bank
        self.spaces: dict[str, SideSpace] = {}
        self.time = 0.0
        self.correction = 0.0
        self.own_lane = 0.0
        self.own_station = 0.0
        self.own_speed = 0.0
        self.speed_limit = 200.0
        self.yield_speed = 0.0
        self.has_priority = True

    def update(self, observation: Observation, beliefs: dict[str, OpponentBelief]) -> None:
        self.time = observation.time
        self.correction = 0.0
        self.speed_limit = 200.0
        self.yield_speed = 200.0
        self.has_priority = True
        car = observation.ego
        own_station, own_lane = self.bank.project(car.x, car.y)
        self.own_lane = own_lane
        self.own_station = own_station
        self.own_speed = car.speed
        forward = math.cos(car.heading), math.sin(car.heading)
        visible = {other.name for other in observation.opponents}
        for name in list(self.spaces):
            if name not in visible:
                del self.spaces[name]
        for other in observation.opponents:
            dx, dy = other.state.x - car.x, other.state.y - car.y
            gap = dx * forward[0] + dy * forward[1]
            lateral = -dx * forward[1] + dy * forward[0]
            station, lane = self.bank.project(other.state.x, other.state.y)
            belief = beliefs.get(other.name)
            closing = (
                0.0
                if belief is None
                else (belief.vx - car.vx) * forward[0] + (belief.vy - car.vy) * forward[1]
            )
            future_gap = gap + closing
            overlap = min(gap, future_gap) < 8 and max(gap, future_gap) > -8 and dx * dx + dy * dy < 1600
            track_gap = signed_distance(station, own_station, self.bank.policy.lap_length)
            track_closing = closing if belief is None else belief.speed - car.speed
            separating = track_gap * track_closing >= 0
            if separating and abs(track_gap) >= PASS_RELEASE_END_M:
                self.spaces.pop(other.name, None)
                continue
            space = self.spaces.get(other.name)
            if space is None:
                minimum_lateral = 1.45
                if not overlap or not minimum_lateral < abs(lateral) < 12 or lateral * (lane - own_lane) <= 0:
                    continue
                space = SideSpace(1 if lane > own_lane else -1, lane, 0, observation.time, observation.time)
                self.spaces[other.name] = space
            # A consistent tie-break prevents two blocked cars waiting on each other.
            priority = gap < -1 or (abs(gap) <= 1 and space.side < 0)
            self.has_priority = self.has_priority and priority
            dt = observation.time - space.observed_at
            if dt > 1e-6:
                rate = max(-4.0, min(4.0, (lane - space.lane) / dt))
                space.rate = 0.5 * space.rate + 0.5 * rate
            self.yield_speed = min(self.yield_speed, 0.0 if belief is None else max(0.0, belief.speed - 5))
            space.lane = lane
            space.observed_at = observation.time
            space.track_gap = track_gap
            space.track_closing = track_closing
            if separating and abs(track_gap) > PASS_RELEASE_START_M:
                release = min(1.0, (abs(track_gap) - PASS_RELEASE_START_M) / (PASS_RELEASE_END_M - PASS_RELEASE_START_M))
                space.last_overlap = min(space.last_overlap, observation.time - release)
            elif overlap:
                space.last_overlap = observation.time
            if observation.time - space.last_overlap >= 1:
                del self.spaces[other.name]

    def point(self, station: float, x: float, y: float) -> tuple[float, float]:
        if not self.spaces:
            return x, y
        coordinate = (
            station % self.bank.policy.lap_length * len(self.bank.centre) / self.bank.policy.lap_length
        )
        first = int(coordinate)
        second = (first + 1) % len(self.bank.centre)
        weight = coordinate - first
        centre = self.bank.centre[first] * (1 - weight) + self.bank.centre[second] * weight
        segment = self.bank.segments[first]
        length = math.hypot(float(segment[0]), float(segment[1]))
        nx, ny = -float(segment[1]) / length, float(segment[0]) / length
        lane = (x - float(centre[0])) * nx + (y - float(centre[1])) * ny
        a, b = self.bank.policy.nodes[first], self.bank.policy.nodes[second]
        left = a.left * (1 - weight) + b.left * weight
        right = -(a.right * (1 - weight) + b.right * weight)
        left -= 0.6
        right += 0.6
        lower, upper = right, left
        preview = signed_distance(station, self.own_station, self.bank.policy.lap_length) / max(8.0, self.own_speed)
        preview = max(0.0, min(0.4, preview))
        for space in self.spaces.values():
            release = max(0.0, min(1.0, self.time - space.last_overlap))
            if abs(space.track_gap) >= PASS_RELEASE_START_M and space.track_gap * space.track_closing > 0:
                # The lookahead can rejoin once the cars will have separated at that point.
                gap = abs(space.track_gap + preview * space.track_closing)
                predicted = (gap - PASS_RELEASE_START_M) / (PASS_RELEASE_END_M - PASS_RELEASE_START_M)
                release = min(1.0, max(release, predicted))
                release = release * release * (3 - 2 * release)
            gap = 3.2 + 0.12 * abs(space.rate)
            if space.side > 0:
                bound = space.lane - gap + min(0.0, space.rate * 0.28)
                upper = min(upper, bound + (left - bound) * release)
            else:
                bound = space.lane + gap + max(0.0, space.rate * 0.28)
                lower = max(lower, bound + (right - bound) * release)
        lower, upper = max(right, lower), min(left, upper)
        if lower > upper:
            desired = max(right, min(left, self.own_lane))
            if not self.has_priority:
                self.speed_limit = min(self.speed_limit, self.yield_speed)
        else:
            width = min(0.5, (upper - lower) / 4)
            desired = -self.smooth_min(-lane, -lower, width)
            desired = self.smooth_min(desired, upper, width)
        correction = desired - lane
        self.correction = max(self.correction, abs(correction))
        return x + correction * nx, y + correction * ny

    @staticmethod
    def smooth_min(value: float, bound: float, width: float) -> float:
        # A quadratic join keeps the corridor target and its slope continuous.
        if width <= 0 or value >= bound + width:
            return min(value, bound)
        if value <= bound - width:
            return value
        fraction = (value - bound + width) / (2 * width)
        return bound - width + 2 * width * (fraction - fraction * fraction / 2)
