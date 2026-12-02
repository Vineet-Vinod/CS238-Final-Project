from concurrent.futures import Future, ThreadPoolExecutor

from racing.algorithms.online_mcts import MCTSDriver
from racing.algorithms.online_mcts.online_mcts_dataclasses import Decision, FloatArray
from racing.helpers.environment import DT, RaceEnvironment
from racing.helpers.racing_dataclasses import Action


def parallel_controls(environment: RaceEnvironment, pool: ThreadPoolExecutor) -> dict[str, Action] | None:
    """Run due native searches against one pre-step snapshot, then wait before physics."""
    drivers: dict[str, MCTSDriver] = {}
    due: set[str] = set()
    now = environment.steps * DT
    for racer in environment.racers:
        if racer.failure or racer.finished:
            continue
        driver = racer.driver
        if not isinstance(driver, MCTSDriver):
            raise TypeError("Parallel MCTS control requires an MCTS driver per car")
        drivers[racer.name] = driver
        if driver.options.planning and now + 1e-7 >= driver.next_decision:
            due.add(racer.name)
    if not due:
        return None
    observations = environment.observations()
    pending: dict[str, tuple[FloatArray, FloatArray, Future[Decision]]] = {}
    for name, driver in drivers.items():
        if name not in due:
            continue
        observation = observations[name]
        driver.update_progress(observation)
        state, probabilities = driver.decision_state(observation)
        future = pool.submit(
            driver.planner.search, state, probabilities, driver.seed + driver.stats.decisions * 104729
        )
        pending[name] = state, probabilities, future
    controls = {name: driver.act(observations[name]) for name, driver in drivers.items() if name not in due}
    for name, (state, probabilities, future) in pending.items():
        driver = drivers[name]
        observation = observations[name]
        driver.apply_decision(observation, state, probabilities, future.result())
        driver.next_decision = observation.time + driver.options.decision_seconds
        controls[name] = driver.control(observation)
    return controls
