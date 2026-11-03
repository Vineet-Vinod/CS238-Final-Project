from racing.helpers.environment import DT, RaceEnvironment

TELEMETRY_HEADER = ("time_s", "lap", "station_m", "x_m", "y_m", "speed_kph", "target_kph", "lane_m",
                    "tracking_error_m", "steer", "throttle", "brake", "gear", "on_track", "contact", "lap_invalid")


def telemetry_row(environment: RaceEnvironment, index: int) -> tuple[float | int, ...]:
    from racing.helpers.drivers import TrajectoryDriver

    racer = environment.racers[index]
    state = racer.state
    target = racer.driver.sample(state.progress)[2] if isinstance(racer.driver, TrajectoryDriver) else 0.0
    return (environment.steps * DT, len(racer.laps), state.progress, state.x, state.y, state.speed * 3.6,
            target * 3.6, state.lane, racer.tracking_error, state.steer, state.throttle, state.brake, state.gear,
            int(state.on_track), int(state.barrier_contact), int(state.invalid))
