import json
from pathlib import Path

from racing.helpers.config import Evaluation


def lap_time(seconds: float) -> str:
    milliseconds = int(seconds * 1000 + 0.5)
    return f"{milliseconds // 60000}:{milliseconds // 1000 % 60:02}.{milliseconds % 1000:03}"


def save_report(directory: Path, result: Evaluation) -> None:
    document = Path(__file__).with_name("report.html").read_text()
    replacements = {
        "STATUS": "Three clean laps" if result.valid else "Rejected stint",
        "PUSHLAP": lap_time(result.pushlap_seconds) if result.valid else "Invalid",
        "OUTLAP": lap_time(result.outlap_seconds) if result.completed_laps >= 1 else "Not completed",
        "INLAP": lap_time(result.inlap_seconds) if result.completed_laps >= 3 else "Not completed",
        "DELTA": f"{result.pushlap_seconds - 84.8:+.3f} s" if result.valid else "Unavailable",
        "RESULT": (directory / "best.json").read_text(),
        "MODEL": (directory / "best.ffline").read_text(),
        "TELEMETRY": (directory / "telemetry.csv").read_text(),
    }
    for marker, value in replacements.items():
        token = "{{" + marker + "}}"
        if token not in document:
            raise ValueError(f"Missing report marker: {marker}")
        document = document.replace(token, value)
    (directory / "report.html").write_text(document)


def result_json(result: Evaluation) -> str:
    values = result.model_dump(exclude={"score"})
    values["reference_seconds"] = 84.8
    values["pushlap_delta_seconds"] = result.pushlap_seconds - 84.8 if result.valid else 0.0
    return json.dumps(values, indent=2, allow_nan=False) + "\n"
