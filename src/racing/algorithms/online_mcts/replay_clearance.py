"""Replay the observed cut-in with native AI physics and recorded human positions."""

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.bank import build_bank
from racing.algorithms.online_mcts.online_mcts_dataclasses import ClearanceReplayResult, FloatArray
from racing.algorithms.online_mcts.options import Options
from racing.helpers.config import ROOT
from racing.helpers.environment import car_contact
from racing.helpers.racing_dataclasses import Observation, Opponent
from racing.helpers.simulator import Simulator


def human_pose(
    rows: FloatArray,
    at: float,
    bank_centre: FloatArray,
    bank_segments: FloatArray,
    lap_length: float,
    last_station: float,
    last_lane: float,
) -> tuple[float, float, float, float]:
    index = min(len(rows) - 2, max(0, int(np.searchsorted(rows[:, 0], at, side="right")) - 1))
    first, second = rows[index], rows[index + 1]
    dt = float(second[0] - first[0])
    weight = max(0.0, min(1.0, (at - float(first[0])) / dt))
    x = float(first[1] * (1 - weight) + second[1] * weight)
    y = float(first[2] * (1 - weight) + second[2] * weight)
    vx, vy = float((second[1] - first[1]) / dt), float((second[2] - first[2]) / dt)
    if at <= rows[-1, 0]:
        return x, y, vx, vy
    # The recorded run ends at contact. Continue in its lane while braking for two seconds.
    elapsed = at - float(rows[-1, 0])
    speed = float(rows[-1, 3]) / 3.6
    braking = min(30.0, speed / 2)
    moving = min(elapsed, speed / braking) if braking > 0 else elapsed
    station = last_station + speed * moving - 0.5 * braking * moving * moving
    coordinate = station % lap_length * len(bank_centre) / lap_length
    first_index = int(coordinate)
    weight = coordinate - first_index
    centre = (
        bank_centre[first_index] * (1 - weight) + bank_centre[(first_index + 1) % len(bank_centre)] * weight
    )
    segment = bank_segments[first_index]
    length = math.hypot(float(segment[0]), float(segment[1]))
    tx, ty = float(segment[0]) / length, float(segment[1]) / length
    speed = max(0, speed - braking * elapsed)
    return float(centre[0]) - ty * last_lane, float(centre[1]) + tx * last_lane, tx * speed, ty * speed


def replay(enabled: bool, time_offset: float = 0, heading_offset: float = 0) -> ClearanceReplayResult:
    rows: FloatArray = np.loadtxt(Path(__file__).with_name("human_cut_in.csv"), delimiter=",", skiprows=1)
    bank = build_bank(ROOT / "Content/Data/silverstone.ffline", ROOT / "Content/Data")
    options = Options(
        planning=False,
        normal_speed_kmh=300,
        boost_speed_kmh=300,
        normal_speed_penalty_kmh=0,
        side_clearance=enabled,
    )
    driver = MCTSDriver(bank, options, 8)
    contact: float | None = None
    minimum = math.inf
    reference_error = 0.0
    timings: list[float] = []
    on_track = True
    last_station, last_lane = bank.project(float(rows[-1, 1]), float(rows[-1, 2]))
    with Simulator(ROOT / "Content/Data") as simulator:
        state = simulator.reset(0.01)
        tick = 0
        while state.station < rows[0, 4]:
            state = simulator.step(driver.act(Observation(tick / 120, 1 / 120, state, (), ())))
            tick += 1
        anchor = float(rows[0, 0] + (state.station - rows[0, 4]) / (rows[0, 7] / 3.6))
        human_heading = 0.0
        for step in range(round((float(rows[-1, 0]) + 2 - anchor) * 120) + 1):
            now = anchor + step / 120
            x, y, vx, vy = human_pose(
                rows,
                now + time_offset,
                bank.centre,
                bank.segments,
                bank.policy.lap_length,
                last_station,
                last_lane,
            )
            if math.hypot(vx, vy) > 1e-6:
                human_heading = math.atan2(vy, vx)
            human = replace(
                state,
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                heading=human_heading + heading_offset,
                speed=math.hypot(vx, vy),
            )
            observation = Observation(now, 1 / 120, state, (Opponent("human", human),), ())
            began = time.perf_counter()
            action = driver.act(observation)
            timings.append((time.perf_counter() - began) * 1000)
            if car_contact(state, human) and contact is None:
                contact = now
            if abs(now - float(rows[-1, 0])) < 1 / 120:
                reference_error = math.hypot(state.x - float(rows[-1, 5]), state.y - float(rows[-1, 6]))
            minimum = min(minimum, math.hypot(state.x - x, state.y - y))
            on_track = on_track and state.on_track
            state = simulator.step(action)
    return ClearanceReplayResult(
        enabled,
        time_offset,
        heading_offset,
        contact,
        minimum,
        driver.clearance.maximum_correction,
        on_track,
        float(np.percentile(timings, 99)),
        max(timings),
        reference_error,
    )
