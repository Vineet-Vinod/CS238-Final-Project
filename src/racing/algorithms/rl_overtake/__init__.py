import json
import math
import random
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from racing.algorithms.hill_climb import CAR_LENGTH_METRES, FollowingDriver
from racing.algorithms.hill_climb import Options as FollowingOptions
from racing.helpers.config import DriverConfig, RaceConfig
from racing.helpers.drivers import clamp
from racing.helpers.files import atomic_write
from racing.helpers.line import RacingLineDriver
from racing.helpers.policy import load
from racing.helpers.racing_dataclasses import Action, CarState, Observation, Policy, PolicyContext
from racing.helpers.session import main as run_cli
from racing.helpers.simulator import Simulator

ATTACKER_ACTIONS = ("follow", "setup_run", "pass_left", "pass_right")
DEFENDER_ACTIONS = ("hold_line", "block_left", "block_right")
DEFAULT_POLICY_PATH = Path(__file__).with_name("policy.json")


class TabularQPolicy:
    """Compact Semi-MDP tabular Q-policy with action masking and JSON persistence."""

    def __init__(self, num_actions: int, table: dict[str, list[float]] | None = None) -> None:
        self.record_updates = False
        self.transitions: list[tuple[str, int, float, str | None, tuple[int, ...], int]] = []
        self.num_actions = num_actions
        self.table: dict[str, list[float]] = {k: list(v) for k, v in (table or {}).items()}

    def values(self, state_key: str) -> list[float]:
        row = self.table.get(state_key)
        if row is None:
            row = [0.0] * self.num_actions
            self.table[state_key] = row
        return row

    def select(
        self,
        state_key: str,
        valid_actions: tuple[int, ...],
        epsilon: float = 0.0,
        rng: random.Random | None = None,
    ) -> int:
        candidates = valid_actions or tuple(range(self.num_actions))
        if epsilon > 0.0 and rng is not None and rng.random() < epsilon:
            return rng.choice(candidates)
        q_row = self.table.get(state_key, [0.0] * self.num_actions)
        best_value = max(q_row[action] for action in candidates)
        for action in candidates:
            if q_row[action] >= best_value - 1e-9:
                return action
        return candidates[0]

    def update(
        self,
        state_key: str,
        action: int,
        reward: float,
        next_state_key: str | None,
        next_valid_actions: tuple[int, ...],
        alpha: float = 0.2,
        gamma: float = 0.96,
        steps: int = 1,
    ) -> float:
        if self.record_updates:
            self.transitions.append((state_key, action, reward, next_state_key, next_valid_actions, steps))
        q_row = self.values(state_key)
        target = reward
        if next_state_key is not None and next_valid_actions:
            next_row = self.values(next_state_key)
            target += (gamma**steps) * max(next_row[a] for a in next_valid_actions)
        td_error = target - q_row[action]
        q_row[action] += alpha * td_error
        return td_error


    def replay_episode(self, alpha: float, gamma: float) -> None:
        """Backward experience replay propagates sparse pass outcomes through the episode."""
        recording = self.record_updates
        self.record_updates = False
        for _ in range(4):
            for state, action, reward, next_state, valid, duration in reversed(self.transitions):
                self.update(state, action, reward, next_state, valid, alpha, gamma, duration)
        self.transitions.clear()
        self.record_updates = recording


def load_policy_bundle(path: Path) -> tuple[TabularQPolicy, TabularQPolicy]:
    payload = json.loads(path.read_text())
    attacker = TabularQPolicy(len(ATTACKER_ACTIONS), payload.get("attacker"))
    defender = TabularQPolicy(len(DEFENDER_ACTIONS), payload.get("defender"))
    return attacker, defender


def save_policy_bundle(
    path: Path,
    attacker: TabularQPolicy,
    defender: TabularQPolicy,
    metadata: dict[str, JsonValue] | None = None,
) -> None:
    payload: dict[str, object] = {
        "metadata": metadata or {},
        "attacker": {k: [round(x, 6) for x in v] for k, v in sorted(attacker.table.items())},
        "defender": {k: [round(x, 6) for x in v] for k, v in sorted(defender.table.items())},
    }
    atomic_write(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


class TacticalLineDriver(FollowingDriver):
    """Shared smooth spatial lane-offset tracker and collision safety shield."""

    def __init__(
        self,
        policy: Policy,
        plan: list[tuple[float, float, float]],
        tuning: dict[str, float | list[float]],
        options: FollowingOptions,
        edge_margin_metres: float = 0.40,
    ) -> None:
        super().__init__(policy, plan, tuning, options)
        self.edge_margin_metres = edge_margin_metres
        self.start_station = 0.0
        self.start_offset = 0.0
        self.target_offset = 0.0
        self.ramp_metres = 85.0

    def _node(self, station: float) -> tuple[int, int, float]:
        coordinate = station % self.policy.lap_length / self.policy.lap_length * len(self.policy.nodes)
        first = int(coordinate) % len(self.policy.nodes)
        return first, (first + 1) % len(self.policy.nodes), coordinate - math.floor(coordinate)

    def _room_and_line(self, station: float, side: float) -> tuple[float, float]:
        first, second, blend = self._node(station)
        a, b = self.policy.nodes[first], self.policy.nodes[second]
        if side >= 0.0:
            first_room, second_room = a.left - a.offset, b.left - b.offset
        else:
            first_room, second_room = a.right + a.offset, b.right + b.offset
        line_offset = a.offset + (b.offset - a.offset) * blend
        return first_room + (second_room - first_room) * blend, line_offset

    def _raw_speed(self, station: float) -> float:
        coordinate = station % self.policy.lap_length / self.policy.lap_length * len(self.plan)
        first = int(coordinate) % len(self.plan)
        blend = coordinate - math.floor(coordinate)
        return self.plan[first][2] + (self.plan[(first + 1) % len(self.plan)][2] - self.plan[first][2]) * blend

    def offset_at(self, station: float) -> float:
        lap = self.policy.lap_length
        distance = (station - self.start_station + lap / 2) % lap - lap / 2
        if distance < -20.0 or distance >= self.ramp_metres:
            raw = self.target_offset
        elif distance <= 0.0:
            raw = self.start_offset
        else:
            phase = 0.5 - 0.5 * math.cos(math.pi * distance / self.ramp_metres)
            raw = self.start_offset + (self.target_offset - self.start_offset) * phase
        if abs(raw) <= 1e-4:
            return 0.0
        side = 1.0 if raw > 0.0 else -1.0
        room, _ = self._room_and_line(station, side)
        return side * min(abs(raw), max(0.0, room - self.edge_margin_metres))

    def set_lateral_target(self, current_station: float, target: float, ramp_metres: float = 85.0) -> None:
        if abs(target - self.target_offset) < 0.08:
            return
        self.start_offset = self.offset_at(current_station)
        self.start_station = current_station
        self.target_offset = target
        self.ramp_metres = ramp_metres

    def sample(self, station: float) -> tuple[float, float, float]:
        x, y, speed = RacingLineDriver.sample(self, station)
        offset = self.offset_at(station)
        if abs(offset) <= 1e-4:
            return x, y, speed
        first, second, blend = self._node(station)
        a, b = self.policy.nodes[first], self.policy.nodes[second]
        tangent_x = a.tangent_x + (b.tangent_x - a.tangent_x) * blend
        tangent_y = a.tangent_y + (b.tangent_y - a.tangent_y) * blend
        magnitude = max(0.001, math.hypot(tangent_x, tangent_y))
        return x - tangent_y / magnitude * offset, y + tangent_x / magnitude * offset, speed

    def _shield_longitudinal(
        self,
        observation: Observation,
        action: Action,
        gap_metres: float,
        headway_seconds: float,
        lateral_clearance: float = 2.35,
        yield_behind_name: str = "",
    ) -> Action:
        car = observation.ego
        throttle, brake = action.throttle, action.brake
        for opponent in observation.opponents:
            other = opponent.state
            distance = (other.station - car.station + car.lap_length / 2) % car.lap_length - car.lap_length / 2
            yield_behind = opponent.name == yield_behind_name and distance > -7.5
            same_corridor = 0.0 < distance < 48.0 and abs(other.lane - car.lane) < lateral_clearance
            if same_corridor or yield_behind:
                desired = 8.5 if yield_behind else (gap_metres + max(0.0, car.speed) * headway_seconds)
                clearance = distance - CAR_LENGTH_METRES
                target_speed = max(0.0, other.speed + (clearance - desired) * 0.9)
                difference = target_speed - car.speed
                throttle = min(throttle, clamp(difference / 5.0))
                brake = max(brake, clamp(-difference / 14.0))
        return Action(action.steer, throttle, brake)


class DefenderOptions(FollowingOptions):
    pace: float = Field(default=0.89, gt=0, le=1)
    strategy: Literal["hold", "inside", "outside", "adaptive", "rl"] = "adaptive"
    defend_trigger_metres: float = Field(default=45, ge=15, le=90)
    defend_offset_metres: float = Field(default=2.6, ge=1.5, le=4.0)
    ramp_metres: float = Field(default=85, ge=50, le=200)
    hold_metres: float = Field(default=200, ge=80, le=450)
    warmup_laps: int = Field(default=1, ge=0, le=10)
    policy_path: Path = DEFAULT_POLICY_PATH


class StrategicDefenderDriver(TacticalLineDriver):
    """Multi-strategy defender supporting passive, heuristic, and learned blocking."""

    def __init__(
        self,
        policy: Policy,
        plan: list[tuple[float, float, float]],
        tuning: dict[str, float | list[float]],
        options: DefenderOptions,
        q_policy: TabularQPolicy | None = None,
    ) -> None:
        super().__init__(policy, plan, tuning, options)
        self.strategy = options.strategy
        self.defend_trigger = options.defend_trigger_metres
        self.defend_offset = options.defend_offset_metres
        self.defend_ramp = options.ramp_metres
        self.hold_metres = options.hold_metres
        self.warmup_laps = options.warmup_laps
        self.q_policy = q_policy or load_policy_bundle(options.policy_path)[1]
        self.epsilon = 0.0
        self.rng = random.Random(0)
        self.force_launched = False
        self.last_decision_station: float | None = None
        self.last_state_key: str | None = None
        self.last_action = 0
        self.last_valid_actions: tuple[int, ...] = (0,)
        self.decision_counter = 0

    def reset_episode(self, station: float, force_launched: bool = False) -> None:
        self.start_station = station
        self.start_offset = 0.0
        self.target_offset = 0.0
        self.force_launched = force_launched
        self.last_decision_station = None
        self.last_state_key = None
        self.last_action = 0
        self.decision_counter = 0

    def _encode_defender_state(
        self, car: CarState, attacker: CarState, behind_metres: float
    ) -> tuple[str, tuple[int, ...], float, float]:
        gap_bin = 0 if behind_metres <= 18.0 else (1 if behind_metres <= 30.0 else 2)
        closing_bin = 1 if attacker.speed - car.speed >= 1.2 else 0
        min_v_240 = min(self._raw_speed(car.station + d) for d in (40.0, 120.0, 200.0, 240.0))
        regime = 0 if min_v_240 < 62.0 else (1 if min_v_240 >= 75.0 else 2)
        left_room = min(self._room_and_line(car.station + d, 1.0)[0] for d in range(0, 251, 50))
        right_room = min(self._room_and_line(car.station + d, -1.0)[0] for d in range(0, 251, 50))
        _, att_line = self._room_and_line(attacker.station, 1.0)
        att_rel = attacker.lane - att_line
        att_side_bin = 0 if abs(att_rel) <= 0.7 else (1 if att_rel > 0.0 else 2)
        valid = [0]
        if regime != 0 and left_room >= self.defend_offset + 0.45:
            valid.append(1)
        if regime != 0 and right_room >= self.defend_offset + 0.45:
            valid.append(2)
        key = f"{gap_bin}:{closing_bin}:{regime}:{att_side_bin}:{int(1 in valid)}:{int(2 in valid)}"
        return key, tuple(valid), left_room, right_room

    def act(self, observation: Observation) -> Action:
        car = observation.ego
        launched = (
            self.force_launched
            or car.completed_laps >= self.warmup_laps
        )

        overlapped = False
        line_occupied_close = False
        nearest_attacker: tuple[float, CarState] | None = None
        for opponent in observation.opponents:
            behind = (car.station - opponent.state.station + car.lap_length / 2) % car.lap_length
            behind -= car.lap_length / 2
            _, opp_line = self._room_and_line(opponent.state.station, 1.0)
            opp_rel = opponent.state.lane - opp_line
            if -9.0 <= behind <= 12.0:
                overlapped = True
            if -9.0 <= behind <= 20.0 and abs(opp_rel) < 1.8:
                line_occupied_close = True
            if 12.0 < behind <= self.defend_trigger and (
                nearest_attacker is None or behind < nearest_attacker[0]
            ):
                nearest_attacker = (behind, opponent.state)

        held_distance = (
            self.hold_metres
            if self.last_decision_station is None
            else (car.station - self.last_decision_station) % car.lap_length
        )
        min_v_200 = min(self._raw_speed(car.station + d) for d in (30.0, 100.0, 180.0))

        if not launched or self.strategy == "hold":
            self.set_lateral_target(car.station, 0.0, self.defend_ramp)
            self.last_state_key = None
        elif overlapped:
            # Fair racing & no-moving-under-braking rule: hold committed lane when overlapped/close.
            pass
        elif nearest_attacker is None or min_v_200 < 62.0:
            if not line_occupied_close and (held_distance >= 0.5 * self.hold_metres or min_v_200 < 60.0):
                self.set_lateral_target(car.station, 0.0, self.defend_ramp)
                self.last_action = 0
                self.last_state_key = None
        elif held_distance >= self.hold_metres:
            behind_m, attacker = nearest_attacker
            state_key, valid, left_room, right_room = self._encode_defender_state(car, attacker, behind_m)
            self.last_state_key = state_key
            self.last_valid_actions = valid
            if self.strategy == "outside":
                prefer = 1 if left_room >= right_room else 2
                chosen = prefer if prefer in valid else 0
            elif self.strategy == "inside":
                prefer = 2 if left_room >= right_room else 1
                chosen = prefer if prefer in valid else 0
            elif self.strategy == "adaptive":
                _, att_line = self._room_and_line(attacker.station, 1.0)
                att_rel = attacker.lane - att_line
                if abs(att_rel) > 0.7:
                    prefer = 1 if att_rel > 0.0 else 2
                else:
                    prefer = 1 if left_room >= right_room else 2
                chosen = prefer if prefer in valid else (1 if 1 in valid else (2 if 2 in valid else 0))
            else:
                chosen = self.q_policy.select(state_key, valid, self.epsilon, self.rng)

            offset = 0.0 if chosen == 0 else (self.defend_offset if chosen == 1 else -self.defend_offset)
            _, att_line = self._room_and_line(attacker.station, 1.0)
            if (
                behind_m < 18.0
                and abs(offset - (attacker.lane - att_line)) < 2.0
                and abs(self.target_offset - offset) > 1.0
            ):
                offset = self.target_offset
            self.last_action = chosen
            self.last_decision_station = car.station
            self.decision_counter += 1
            self.set_lateral_target(car.station, offset, self.defend_ramp)

        raw_action = RacingLineDriver.act(self, observation)
        return self._shield_longitudinal(observation, raw_action, self.gap, self.headway)


class Options(FollowingOptions):
    pace: float = Field(default=0.95, gt=0, le=1)
    attack_pace: float = Field(default=1.0, gt=0, le=1)
    pass_pace: float = Field(default=0.975, gt=0, le=1)
    headway: float = Field(default=0.15, ge=0.1, le=3)
    gap_metres: float = Field(default=3.0, ge=2.5, le=30)
    setup_gap_metres: float = Field(default=16.0, ge=8.0, le=30.0)
    setup_headway: float = Field(default=0.28, ge=0.15, le=1.0)
    tactical_range_metres: float = Field(default=48.0, ge=20.0, le=120.0)
    pass_clearance_metres: float = Field(default=2.65, ge=2.3, le=4.5)
    ramp_metres: float = Field(default=85.0, ge=50.0, le=200.0)
    max_pass_metres: float = Field(default=540.0, ge=200.0, le=900.0)
    merge_ahead_metres: float = Field(default=9.0, ge=5.0, le=25.0)
    decision_steps: int = Field(default=45, ge=15, le=180)
    warmup_laps: int = Field(default=1, ge=0, le=10)
    policy_path: Path = DEFAULT_POLICY_PATH

    @model_validator(mode="after")
    def validate_paces(self) -> Self:
        if self.attack_pace <= self.pace:
            raise ValueError("attack_pace must exceed safe warmup pace")
        return self


class RLOvertakingDriver(TacticalLineDriver):
    """Hierarchical Semi-MDP RL overtaking driver over temporally extended options."""

    def __init__(
        self,
        policy: Policy,
        plan: list[tuple[float, float, float]],
        tuning: dict[str, float | list[float]],
        options: Options,
        q_policy: TabularQPolicy | None = None,
    ) -> None:
        super().__init__(policy, plan, tuning, options)
        self.safe_pace = options.pace
        self.attack_pace = options.attack_pace
        self.pass_pace = options.pass_pace
        self.setup_gap = options.setup_gap_metres
        self.setup_headway = options.setup_headway
        self.tactical_range = options.tactical_range_metres
        self.pass_clearance = options.pass_clearance_metres
        self.pass_ramp = options.ramp_metres
        self.max_pass_metres = options.max_pass_metres
        self.merge_ahead = options.merge_ahead_metres
        self.decision_steps = options.decision_steps
        self.warmup_laps = options.warmup_laps
        self.q_policy = q_policy or load_policy_bundle(options.policy_path)[0]

        self.epsilon = 0.0
        self.rng = random.Random(0)
        self.force_launched = False
        self.current_action = 0
        self.option_start_station = 0.0
        self.steps_until_decision = 0
        self.target_opponent = ""
        self.completed_passes = 0
        self.active_pass_counted = False
        self.last_state_key: str | None = None
        self.last_valid_actions: tuple[int, ...] = (0, 1)
        self.decision_counter = 0

    def reset_episode(self, station: float, force_launched: bool = False) -> None:
        self.start_station = station
        self.start_offset = 0.0
        self.target_offset = 0.0
        self.force_launched = force_launched
        self.current_action = 0
        self.option_start_station = station
        self.steps_until_decision = 0
        self.target_opponent = ""
        self.completed_passes = 0
        self.active_pass_counted = False
        self.last_state_key = None
        self.decision_counter = 0

    def _candidate_pass_offsets(self, station: float, opponent: CarState) -> tuple[float | None, float | None]:
        _, opp_line = self._room_and_line(opponent.station, 1.0)
        opp_rel = opponent.lane - opp_line

        # Switchback onto racing line (0.0m) when opponent blocks >= 2.05m off-line; else off-line pass!
        left_target = 0.0 if opp_rel <= -2.05 else max(2.60, opp_rel + self.pass_clearance)
        right_target = 0.0 if opp_rel >= 2.05 else min(-2.60, opp_rel - self.pass_clearance)

        left_ok = left_target <= 4.8
        right_ok = abs(right_target) <= 4.8
        for d in range(0, 401, 35):
            if left_target > 0.15:
                room_l, _ = self._room_and_line(station + d, 1.0)
                if room_l < left_target + 0.40:
                    left_ok = False
            if right_target < -0.15:
                room_r, _ = self._room_and_line(station + d, -1.0)
                if room_r < abs(right_target) + 0.40:
                    right_ok = False
        return (left_target if left_ok else None), (right_target if right_ok else None)

    def encode_tactical_state(
        self, car: CarState, opponent: CarState, distance: float
    ) -> tuple[str, tuple[int, ...], float | None, float | None]:
        gap_bin = 0 if distance <= 16.0 else (1 if distance <= 32.0 else 2)
        closing_bin = 1 if car.speed - opponent.speed >= 1.2 else 0

        v_now = self._raw_speed(car.station)
        v_140 = self._raw_speed(car.station + 140.0)
        min_v_160 = min(self._raw_speed(car.station + d) for d in (0.0, 50.0, 105.0, 160.0))
        min_v_420 = min(self._raw_speed(car.station + d) for d in range(80, 421, 50))
        if min_v_160 < 56.0 and v_140 < v_now + 8.0:
            regime = 0  # Heavy braking / slow corner entry
        elif v_140 >= 70.0 and min_v_420 >= 70.0:
            regime = 1  # Sustained high-speed straight or corner-exit acceleration onto straight
        else:
            regime = 2  # Medium speed / short chute

        left_off, right_off = self._candidate_pass_offsets(car.station, opponent)
        left_bin = 0 if left_off is None else (2 if left_off <= 0.15 else 1)
        right_bin = 0 if right_off is None else (2 if abs(right_off) <= 0.15 else 1)
        if left_bin == 1 and right_bin == 1:
            room_l = min(self._room_and_line(car.station + d, 1.0)[0] for d in range(0, 321, 80))
            room_r = min(self._room_and_line(car.station + d, -1.0)[0] for d in range(0, 321, 80))
            if room_l >= room_r:
                left_bin = 2
            else:
                right_bin = 2

        valid = [0, 1]
        if left_off is not None and regime == 1:
            valid.append(2)
        if right_off is not None and regime == 1:
            valid.append(3)
        # Distinguish corners with similar speed/room but different downstream geometry.
        sector = int(car.station % car.lap_length / car.lap_length * 24)
        state_key = f"{sector}:{gap_bin}:{closing_bin}:{regime}:{left_bin}:{right_bin}"
        return state_key, tuple(valid), left_off, right_off

    def act(self, observation: Observation) -> Action:
        car = observation.ego
        launched = (
            self.force_launched
            or car.completed_laps >= self.warmup_laps
        )

        tracked: tuple[float, str, CarState] | None = None
        for opponent in observation.opponents:
            dist = (opponent.state.station - car.station + car.lap_length / 2) % car.lap_length - car.lap_length / 2
            if opponent.name == self.target_opponent and -16.0 <= dist <= self.tactical_range + 10.0:
                tracked = (dist, opponent.name, opponent.state)
                break
        if tracked is None:
            for opponent in observation.opponents:
                dist = (
                    (opponent.state.station - car.station + car.lap_length / 2) % car.lap_length
                    - car.lap_length / 2
                )
                if -10.0 <= dist <= self.tactical_range and (
                    tracked is None or abs(dist) < abs(tracked[0])
                ):
                    tracked = (dist, opponent.name, opponent.state)

        min_v_180 = min(self._raw_speed(car.station + d) for d in (30.0, 90.0, 150.0, 180.0))
        yield_behind = ""

        if not launched or tracked is None:
            self.current_action = 0
            self.target_opponent = ""
            self.active_pass_counted = False
            self.steps_until_decision = 0
            self.last_state_key = None
            self.set_lateral_target(car.station, 0.0, self.pass_ramp)
        else:
            dist, opp_name, opp_state = tracked
            self.target_opponent = opp_name

            if dist < -self.merge_ahead:
                if not self.active_pass_counted:
                    self.completed_passes += 1
                    self.active_pass_counted = True
                self.current_action = 0
                self.steps_until_decision = 0
                self.last_state_key = None
                self.set_lateral_target(car.station, 0.0, self.pass_ramp)
            elif self.current_action in (2, 3):
                _, opp_line = self._room_and_line(opp_state.station, 1.0)
                opp_rel = opp_state.lane - opp_line
                block_tol = 1.85 if abs(self.target_offset) <= 0.15 else 2.20
                lane_blocked_ahead = dist > 7.5 and abs(self.target_offset - opp_rel) < block_tol
                cur_off = self.offset_at(car.station)
                ahead_room = (
                    min(self._room_and_line(car.station + d, 1.0 if cur_off >= 0.0 else -1.0)[0] for d in (25.0, 70.0, 115.0))
                    if abs(cur_off) > 0.25
                    else 99.0
                )
                room_or_corner_abort = (
                    abs(cur_off) > 0.25 and (ahead_room < abs(cur_off) + 0.35 or min_v_180 < 64.0)
                )
                pass_travel = (car.station - self.option_start_station) % car.lap_length

                if room_or_corner_abort and dist > -6.5:
                    yield_behind = opp_name
                    if dist > 5.5:
                        self.current_action = 0
                        self.steps_until_decision = 0
                        self.set_lateral_target(car.station, 0.0, self.pass_ramp)
                elif lane_blocked_ahead or pass_travel >= self.max_pass_metres:
                    self.current_action = 0
                    self.steps_until_decision = 0

            if dist > 0.0 and self.current_action not in (2, 3):
                if self.steps_until_decision > 0:
                    self.steps_until_decision -= 1
                if self.steps_until_decision <= 0:
                    state_key, valid, left_off, right_off = self.encode_tactical_state(car, opp_state, dist)
                    selection_key = state_key
                    if state_key not in self.q_policy.table:
                        # At deployment a gap bin may be unseen. Generalize only across
                        # gap, preserving sector, closing speed, geometry and lane masks.
                        parts = state_key.split(":")
                        neighbors = [key for key in self.q_policy.table
                                     if len(key.split(":")) == 6
                                     and key.split(":")[0] == parts[0]
                                     and key.split(":")[2:] == parts[2:]]
                        if neighbors:
                            selection_key = min(neighbors, key=lambda key: abs(int(key.split(":")[1]) - int(parts[1])))
                    chosen = self.q_policy.select(selection_key, valid, self.epsilon, self.rng)
                    self.last_state_key = state_key
                    self.last_valid_actions = valid
                    self.current_action = chosen
                    self.option_start_station = car.station
                    self.steps_until_decision = self.decision_steps
                    self.decision_counter += 1
                    if chosen == 2 and left_off is not None:
                        self.active_pass_counted = False
                        self.set_lateral_target(car.station, left_off, self.pass_ramp)
                    elif chosen == 3 and right_off is not None:
                        self.active_pass_counted = False
                        self.set_lateral_target(car.station, right_off, self.pass_ramp)
                    else:
                        self.set_lateral_target(car.station, 0.0, self.pass_ramp)

        _, line_here = self._room_and_line(car.station, 1.0)
        off_line = (
            abs(car.lane - line_here) > 0.90
            or abs(self.offset_at(car.station)) > 0.20
            or abs(self.target_offset) > 0.20
        )
        if not launched or tracked is None or self.active_pass_counted:
            self.pace = self.safe_pace
        elif off_line:
            self.pace = self.pass_pace
        else:
            self.pace = self.attack_pace

        try:
            raw_action = RacingLineDriver.act(self, observation)
        finally:
            self.pace = self.safe_pace

        gap = self.setup_gap if self.current_action == 1 else self.gap
        headway = self.setup_headway if self.current_action == 1 else self.headway
        on_line_switchback = self.current_action in (2, 3) and abs(self.target_offset) <= 0.15
        lat_clear = 2.15 if on_line_switchback else 2.35
        return self._shield_longitudinal(
            observation,
            raw_action,
            gap_metres=gap,
            headway_seconds=headway,
            lateral_clearance=lat_clear,
            yield_behind_name=yield_behind,
        )


def make_defender(context: PolicyContext, parameters: dict[str, JsonValue]) -> StrategicDefenderDriver:
    options = DefenderOptions.model_validate(parameters)
    with Simulator(context.data) as simulator:
        policy = load(options.line, simulator)
        return StrategicDefenderDriver(policy, simulator.plan(), simulator.tuning(), options)


def make_driver(context: PolicyContext, parameters: dict[str, JsonValue]) -> RLOvertakingDriver:
    options = Options.model_validate(parameters)
    with Simulator(context.data) as simulator:
        policy = load(options.line, simulator)
        return RLOvertakingDriver(policy, simulator.plan(), simulator.tuning(), options)


def race_config() -> RaceConfig:
    racers = (
        DriverConfig(
            name="defender",
            algorithm="racing.algorithms.rl_overtake:make_defender",
            parameters={"pace": 0.89, "strategy": "hold"},
        ),
        DriverConfig(name="rl-overtaker", algorithm="racing.algorithms.rl_overtake:make_driver"),
    )
    return RaceConfig(racers=racers, laps=3, follow=racers[-1].name)


def main() -> int:
    return run_cli(race_config())
