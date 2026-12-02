import gc
import time
from collections.abc import Iterator
from contextlib import contextmanager

from racing.helpers.racing_dataclasses import GCTimings


@contextmanager
def monitor_gc() -> Iterator[GCTimings]:
    timings = GCTimings()
    started = 0.0

    def record(phase: str, info: dict[str, int]) -> None:
        nonlocal started
        if phase == "start":
            started = time.perf_counter()
        elif phase == "stop":
            timings.elapsed_ms += (time.perf_counter() - started) * 1000
            timings.collections += 1
            timings.generation_two += int(info["generation"] == 2)

    gc.callbacks.append(record)
    try:
        yield timings
    finally:
        gc.callbacks.remove(record)
