import csv
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from racing.config import DriverConfig, RaceConfig
from racing.environment import DT, RaceEnvironment
from racing.options import Evaluation

if TYPE_CHECKING:
    from racing.simulator import Simulator

TELEMETRY_HEADER = ("time_s", "lap", "station_m", "x_m", "y_m", "speed_kph", "target_kph", "lane_m",
                    "tracking_error_m", "steer", "throttle", "brake", "gear", "on_track", "contact", "lap_invalid")


def telemetry_row(environment: RaceEnvironment, index: int) -> tuple[float | int, ...]:
    from racing.drivers import RacingLineDriver

    racer = environment.racers[index]
    state = racer.state
    target = racer.driver.sample(state.progress)[2] if isinstance(racer.driver, RacingLineDriver) else 0.0
    return (environment.steps * DT, len(racer.laps), state.progress, state.x, state.y, state.speed * 3.6,
            target * 3.6, state.lane, racer.tracking_error, state.steer, state.throttle, state.brake, state.gear,
            int(state.on_track), int(state.barrier_contact), int(state.invalid))


def evaluate(simulator: "Simulator", text: str, telemetry: Path | None) -> Evaluation:
    from racing.drivers import RacingLineDriver
    from racing.policy import parse_canonical

    policy = parse_canonical(simulator.normalize(text))
    # Reuse the caller's loaded simulator rather than reloading data for each candidate.
    driver = RacingLineDriver(policy, simulator.plan(), simulator.tuning())
    config = RaceConfig(racers=(DriverConfig(name="baseline", algorithm="brake"),),
                        fail_on_invalid=True, telemetry=False, collisions="ghost")
    environment = RaceEnvironment(config, simulators=(simulator,))
    racer = environment.racers[0]
    racer.driver = driver
    racer.algorithm = "racing_line"
    state = racer.state
    with environment, ExitStack() as stack:
        writer = None
        if telemetry is not None:
            output = stack.enter_context(telemetry.open("w", newline=""))
            writer = csv.writer(output)
            writer.writerow(TELEMETRY_HEADER)
        while not environment.done:
            environment.step()
            if writer and (environment.steps - 1) % 4 == 0:
                writer.writerow(telemetry_row(environment, 0))
    racer = environment.racers[0]
    laps = [lap.seconds for lap in racer.laps]
    laps += [0.0] * (3 - len(laps))
    valid = racer.finished and all(lap.valid for lap in racer.laps)
    return Evaluation(valid=valid, outlap_seconds=laps[0], pushlap_seconds=laps[1], inlap_seconds=laps[2],
                      simulated_seconds=environment.steps * DT, distance_metres=racer.distance,
                      completed_laps=len(racer.laps), maximum_tracking_error_metres=racer.maximum_tracking_error,
                      failure_station_metres=racer.failure_station, failure=racer.failure,
                      score=laps[1] if valid else 1000000.0 + 3 * state.lap_length - racer.distance)
