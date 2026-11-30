"""Build a standalone replay and measurement report from the native runner's CSVs."""

import argparse
import csv
import html
import json
from pathlib import Path


def build_report(directory: Path, template: Path) -> Path:
    frames: dict[str, list[list[float]]] = {}
    with (directory / "race.csv").open() as stream:
        for row in csv.DictReader(stream):
            frames.setdefault(row["time_s"], []).append(
                [
                    *(
                        float(row[key])
                        for key in (
                            "car",
                            "x_m",
                            "y_m",
                            "heading",
                            "speed_mps",
                            "line",
                            "target",
                            "active",
                        )
                    ),
                    float(row.get("pace", "1")),
                    float(bool(row.get("yield_to", ""))),
                    float(row.get("speed_cap_kmh", "0")),
                    float(bool(row.get("boost_to", ""))),
                ]
            )
    lines: dict[str, list[list[float]]] = {}
    offsets: dict[str, list[float]] = {}
    with (directory / "trajectories.csv").open() as stream:
        for row in csv.DictReader(stream):
            lines.setdefault(row["line"], []).append([float(row["x_m"]), float(row["y_m"])])
            offsets.setdefault(row["line"], []).append(float(row["lane_m"]))
    paths = list(lines.values())
    lanes = list(offsets.values())
    road: list[list[float]] = []
    # Recover the centreline from offsets measured along the shared track normal.
    for sample in range(len(paths[0])):
        low = min(range(len(paths)), key=lambda line: lanes[line][sample])
        high = max(range(len(paths)), key=lambda line: lanes[line][sample])
        span = lanes[high][sample] - lanes[low][sample]
        if abs(span) < 0.000001:
            road.append(paths[0][sample])
        else:
            factor = lanes[low][sample] / span
            road.append(
                [
                    paths[low][sample][axis] - factor * (paths[high][sample][axis] - paths[low][sample][axis])
                    for axis in (0, 1)
                ]
            )
    summary = (directory / "summary.json").read_text()
    rows: list[str] = []
    for result in sorted(directory.parent.glob("*/summary.json")):
        rows.append(
            f"<details><summary>{html.escape(result.parent.name)}</summary><pre>{html.escape(result.read_text())}</pre></details>"
        )
    events: list[dict[str, str]] = []
    if (directory / "passes.csv").exists():
        with (directory / "passes.csv").open() as stream:
            events = list(csv.DictReader(stream))
    data = {
        "times": [float(time) for time in frames],
        "frames": list(frames.values()),
        "lines": paths,
        "road": road,
        "passes": events,
    }
    document = template.read_text().replace("__RACE_DATA__", json.dumps(data, separators=(",", ":")))
    document = document.replace("__SUMMARY__", html.escape(summary)).replace("__RESULTS__", "\n".join(rows))
    destination = directory / "report.html"
    destination.write_text(document)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory: Path = args.directory
    print(build_report(directory, Path(__file__).with_name("report.html")))


if __name__ == "__main__":
    main()
