from dataclasses import dataclass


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
