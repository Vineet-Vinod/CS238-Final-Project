import csv
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from racing.algorithms.discrete_trajectories.discrete_trajectories_dataclasses import FloatArray
from racing.helpers.config import ROOT
from racing.helpers.policy import load, serialize
from racing.helpers.simulator import Simulator


@lru_cache(maxsize=2)
def tracking_envelope(line: Path, data: Path) -> FloatArray:
    directory = ROOT / "Build/discrete-racing/reference"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary, Simulator(data) as simulator:
        policy = load(line, simulator)
        telemetry = Path(temporary) / "reference.csv"
        result = simulator.reference_evaluate(serialize(policy), telemetry)
        if not result.valid:
            raise ValueError("The reference tracking stint must be valid")
        errors = np.zeros(len(policy.nodes), dtype=np.float64)
        observed: set[int] = set()
        with telemetry.open() as stream:
            for row in csv.DictReader(stream):
                if row["lap"] != "1":
                    continue
                station = float(row["station_m"]) % policy.lap_length
                sample = int(station / policy.lap_length * len(errors))
                observed.add(sample)
                errors[sample] = max(errors[sample], float(row["tracking_error_m"]))
    indices = np.array(sorted(observed), dtype=np.int64)
    errors = np.interp(np.arange(len(errors)), indices, errors[indices], period=len(errors))
    errors = np.asarray(np.maximum.reduce([np.roll(errors, shift) for shift in (-1, 0, 1)]), dtype=np.float64)
    errors.flags.writeable = False
    return errors
