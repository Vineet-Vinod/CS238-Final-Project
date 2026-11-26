"""Fixed warmup and scripted opponents used by the encounter benchmarks."""
from dataclasses import replace

from racing.algorithms.recurrent_overtake import Defender, TrackDriver, gap
from racing.helpers.drivers import clamp
from racing.helpers.racing_dataclasses import Action, Observation
from racing.helpers.simulator import Simulator


class WarmupDriver(TrackDriver):
    def act(self, observation: Observation) -> Action:
        action = super().act(observation)
        throttle, brake = action.throttle, action.brake
        ego = observation.ego
        for opponent in observation.opponents:
            other = opponent.state
            distance = (other.station - ego.station + ego.lap_length / 2) % ego.lap_length - ego.lap_length / 2
            if distance <= 0 or abs(other.lane - ego.lane) > 2.8:
                continue
            desired = 6 + max(0.0, ego.speed) * 0.65
            target_speed = max(0.0, other.speed + (distance - 5 - desired) * 0.65)
            difference = target_speed - ego.speed
            throttle = min(throttle, clamp(difference / 5))
            brake = max(brake, clamp(-difference / 12))
        return replace(action, throttle=throttle, brake=brake)


class ScriptedDefender(WarmupDriver):
    def __init__(self, simulator: Simulator, kind: Defender, pace: float) -> None:
        super().__init__(simulator, pace)
        self.kind = kind
        self.offset = 0.0
        self.side = 0
        self.started = -100.0

    def sample(self, station: float) -> tuple[float, float, float]:
        x, y, speed = super().sample(station)
        node = self.node(station)
        return (x - node.tangent_y * self.offset, y + node.tangent_x * self.offset,
                speed * (1 - 0.025 * abs(self.offset)))

    def requested_side(self, observation: Observation) -> int:
        # Show a preference, return to neutral, then defend again.
        if not (-65 < gap(observation) < -18 and observation.time % 12 < 5
                and observation.ego.brake < 0.1):
            return 0
        if self.kind == "reactive" and observation.opponents:
            other = observation.opponents[0].state
            return 2 if other.lane > observation.ego.lane else 3
        return {"hold": 0, "protect_left": 2, "protect_right": 3, "reactive": 0}[self.kind]

    def act(self, observation: Observation) -> Action:
        left, right = self.room(observation.ego.station)
        allowed = (True, True, left >= 2.5, right >= 2.5)
        elapsed = observation.time - self.started
        if not (self.side and allowed[self.side] and elapsed < 1.5):
            requested = self.requested_side(observation)
            side = requested if allowed[requested] else 0
            if side != self.side:
                self.started = observation.time
            self.side = side
        if self.side and observation.time - self.started > 12.0:
            self.side = 0
        target = 2.5 if self.side == 2 else -2.5 if self.side == 3 else 0.0
        maximum = 0.65 * observation.dt
        self.offset += clamp(target - self.offset, -maximum, maximum)
        return super().act(observation)
