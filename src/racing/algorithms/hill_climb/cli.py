import argparse
from pathlib import Path

from pydantic import ValidationError

from racing.algorithms.hill_climb.options import Options
from racing.algorithms.hill_climb.trainer import run
from racing.helpers.config import ROOT


class Arguments(argparse.Namespace):
    command: str
    data: Path
    output: Path
    line: Path | None
    evaluations: int
    sweeps: int
    nodes: int
    seed: int
    seconds: float
    lateral_safety: float
    braking_safety: float
    distance_weight: float
    mutation_scale: float
    feedforward: float | None
    centreline: bool
    uniform_grip: bool
    telemetry: bool
    report: bool


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Silverstone hill climbing using the game's physics")
    parser.add_argument("command", choices=("initialize", "evaluate", "train"))
    parser.add_argument("--data", type=Path, default=ROOT / "Content/Generated/Data")
    parser.add_argument("--output", type=Path, default=ROOT / "build/racing/baseline")
    parser.add_argument("--line", type=Path)
    parser.add_argument("--evaluations", type=int, default=1000000)
    parser.add_argument("--sweeps", type=int, default=600)
    parser.add_argument("--nodes", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--lateral-safety", type=float, default=0.82)
    parser.add_argument("--braking-safety", type=float, default=0.65)
    parser.add_argument("--distance-weight", type=float, default=0.0)
    parser.add_argument("--mutation-scale", type=float, default=1.0)
    parser.add_argument("--feedforward", type=float)
    parser.add_argument("--centreline", action="store_true")
    parser.add_argument("--uniform-grip", action="store_true")
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    try:
        options = Options.model_validate({
            "command": args.command, "data": args.data, "output": args.output, "line": args.line,
            "evaluations": args.evaluations, "sweeps": args.sweeps, "nodes": args.nodes,
            "seed": args.seed, "seconds": args.seconds, "lateral_safety": args.lateral_safety,
            "braking_safety": args.braking_safety, "distance_weight": args.distance_weight,
            "mutation_scale": args.mutation_scale, "feedforward": args.feedforward,
            "centreline": args.centreline, "uniform_grip": args.uniform_grip,
            "telemetry": args.telemetry, "report": args.report,
        })
        return run(options)
    except (ValidationError, ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
