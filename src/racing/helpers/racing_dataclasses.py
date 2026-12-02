import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from racing.helpers.config import LapResult
    from racing.helpers.drivers import Driver
    from racing.helpers.simulator import Simulator


@dataclass
class Controller:
    lookahead_metres: float = 6.0
    lookahead_seconds: float = 0.30
    prediction_seconds: float = 0.06
    speed_gain: float = 2.0
    lateral_safety: float = 0.82
    braking_safety: float = 0.65
    acceleration_feedforward: float = 1.0


@dataclass
class Node:
    x: float
    y: float
    tangent_x: float
    tangent_y: float
    left: float
    right: float
    offset: float = 0.0
    speed_scale: float = 1.0
    surface_grip: float = 1.0


@dataclass
class Policy:
    lap_length: float
    controller: Controller
    nodes: list[Node]


@dataclass(frozen=True)
class Action:
    steer: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    automatic: bool = True
    shift_up: bool = False
    shift_down: bool = False

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.steer, self.throttle, self.brake)):
            raise ValueError("Actions must be finite")
        if not -1 <= self.steer <= 1 or not 0 <= self.throttle <= 1 or not 0 <= self.brake <= 1:
            raise ValueError("Action outside steering/pedal bounds")


@dataclass(frozen=True)
class CarState:
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    speed: float
    lateral_speed: float
    yaw_rate: float
    rpm: float
    gear: int
    steer_angle: float
    wheel_spin: float
    elevation: float
    grounded: bool
    pitch: float
    roll: float
    shift_timer: float
    shift_reject_timer: float
    lap_seconds: float
    last_seconds: float
    best_seconds: float
    running: bool
    invalid: bool
    last_valid: bool
    next_gate: int
    completed_laps: int
    previous_station: float
    steer: float
    throttle: float
    brake: float
    automatic: bool
    barrier_contact: bool
    on_track: bool
    pit_overspeed: bool
    station: float
    lane: float
    grip: float
    progress: float
    lap_length: float
    pit_limit: float


@dataclass(frozen=True)
class Opponent:
    name: str
    state: CarState


@dataclass(frozen=True)
class TrackPoint:
    station: float
    x: float
    y: float
    tangent_x: float
    tangent_y: float


@dataclass(frozen=True)
class Observation:
    time: float
    dt: float
    ego: CarState
    opponents: tuple[Opponent, ...]
    preview: tuple[TrackPoint, ...]


@dataclass(frozen=True)
class PolicyContext:
    name: str
    seed: int
    lap_length: float
    track: tuple[TrackPoint, ...]
    data: Path


@dataclass
class Racer:
    name: str
    algorithm: str
    simulator: "Simulator"
    driver: "Driver"
    state: CarState
    laps: list["LapResult"]
    distance: float = 0.0
    failure: str = ""
    elapsed: float = 0.0
    contacts: int = 0
    finished: bool = False
    tracking_error: float = 0.0
    maximum_tracking_error: float = 0.0
    failure_station: float = 0.0
    last_progress: float = 0.0
    stalled_steps: int = 0


@dataclass
class StepTimings:
    observations_ms: float = 0.0
    controllers_ms: float = 0.0
    physics_ms: float = 0.0
    bookkeeping_ms: float = 0.0
    contacts_ms: float = 0.0
    wall_ms: float = 0.0
    cpu_ms: float = 0.0


@dataclass
class ExchangeTimings:
    packet_ms: float = 0.0
    send_ms: float = 0.0
    receive_ms: float = 0.0
    decode_ms: float = 0.0
    pace_ms: float = 0.0
    lateness_ms: float = 0.0
    send_interval_ms: float = 0.0
    reply_interval_ms: float = 0.0


@dataclass
class GCTimings:
    elapsed_ms: float = 0.0
    collections: int = 0
    generation_two: int = 0
