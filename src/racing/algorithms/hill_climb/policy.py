import copy
import ctypes
import math
import random
from pathlib import Path

from racing.algorithms.hill_climb.hill_climb_dataclasses import Controller, Node, Policy
from racing.algorithms.hill_climb.options import Options
from racing.helpers.simulator import Simulator


def float32(value: float) -> float:
    return ctypes.c_float(value).value


def serialize(policy: Policy) -> str:
    config = policy.controller
    lines = [f"FFRACING 3 {len(policy.nodes)} {policy.lap_length:.9g}"]
    lines.append(" ".join(f"{value:.9g}" for value in (
        config.lookahead_metres, config.lookahead_seconds, config.prediction_seconds,
        config.speed_gain, config.lateral_safety, config.braking_safety, config.acceleration_feedforward)))
    for node in policy.nodes:
        lines.append(" ".join(f"{value:.9g}" for value in (
            node.x, node.y, node.tangent_x, node.tangent_y, node.left, node.right,
            node.offset, node.speed_scale, node.surface_grip)))
    return "\n".join(lines) + "\n"


def parse_canonical(text: str) -> Policy:
    lines = text.splitlines()
    header = lines[0].split()
    controller = Controller(*(float(value) for value in lines[1].split()))
    nodes = [Node(*(float(value) for value in line.split())) for line in lines[2:]]
    return Policy(float(header[3]), controller, nodes)


def load(path: Path, simulator: Simulator) -> Policy:
    if path.stat().st_size > 2000000:
        raise ValueError("Policy exceeds the 2 MB limit")
    return parse_canonical(simulator.normalize(path.read_text()))


def track_edge(simulator: Simulator, point: tuple[float, float, float, float], side: float) -> float:
    x, y, tx, ty = (float32(value) for value in point)
    inside = 0.0
    outside = 0.0

    def touches(lane: float) -> bool:
        distance = float32(lane * side)
        return simulator.touches(float32(x + float32(-ty * distance)),
                                 float32(y + float32(tx * distance)), -ty, tx)

    for step in range(1, 101):
        lane = step * 0.25
        if not touches(lane):
            outside = lane
            break
        inside = lane
    if outside == 0.0:
        outside = inside
    for _ in range(10):
        middle = float32((inside + outside) * 0.5)
        if touches(middle):
            inside = middle
        else:
            outside = middle
    return max(0.0, float32(inside - float32(1.3)))


def initialize(simulator: Simulator, options: Options) -> Policy:
    points = simulator.samples(options.nodes)
    nodes = [Node(*point, track_edge(simulator, point, 1.0), track_edge(simulator, point, -1.0))
             for point in points]
    policy = Policy(5891.0, Controller(lateral_safety=options.lateral_safety,
                                    braking_safety=options.braking_safety), nodes)
    policy = parse_canonical(simulator.normalize(
        serialize(policy), 0 if options.centreline else options.sweeps, options.distance_weight))
    if not options.uniform_grip:
        for node, point in zip(policy.nodes, simulator.positions(), strict=True):
            node.surface_grip = simulator.surface(*point)
    return policy


def mutate(best: Policy, generator: random.Random, iteration: int, scale: float) -> Policy:
    candidate = copy.deepcopy(best)
    config = candidate.controller

    def adjust(value: float, magnitude: float, lower: float, upper: float) -> float:
        return float32(min(upper, max(lower, value + generator.gauss(0.0, scale) * magnitude)))

    mutation = generator.randrange(10)
    if mutation == 0:
        config.lookahead_seconds = adjust(config.lookahead_seconds, 0.025, 0.08, 0.7)
        config.lookahead_metres = adjust(config.lookahead_metres, 0.5, 2.0, 18.0)
    elif mutation == 1:
        config.prediction_seconds = adjust(config.prediction_seconds, 0.01, 0.0, 0.2)
        config.braking_safety = adjust(config.braking_safety, 0.025, 0.3, 1.0)
        config.acceleration_feedforward = adjust(config.acceleration_feedforward, 0.1, 0.0, 1.0)
    elif mutation == 2:
        config.lateral_safety = adjust(config.lateral_safety, 0.025, 0.45, 1.6)
        config.speed_gain = adjust(config.speed_gain, 0.2, 0.5, 6.0)
    else:
        centre = generator.randrange(len(candidate.nodes))
        radius = (64, 24, 8)[iteration % 3]
        delta = generator.gauss(0.0, scale) * (0.055 if mutation < 7 else 0.4)
        for offset in range(-radius, radius + 1):
            node = candidate.nodes[(centre + offset) % len(candidate.nodes)]
            weight = 0.5 + 0.5 * math.cos(math.pi * offset / radius)
            if mutation < 7:
                node.speed_scale = float32(min(2.0, max(0.35, node.speed_scale + delta * weight)))
            else:
                node.offset = float32(min(node.left, max(-node.right, node.offset + delta * weight)))
    return candidate
