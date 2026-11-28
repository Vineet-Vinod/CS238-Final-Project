import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

study = Path(sys.argv[1])
colors = ("#1764AB", "#C35A14", "#26825E", "#8A4BA1", "#AD2348")


def read_run(directory):
    result = json.loads((directory / "results.json").read_text())
    frames = defaultdict(dict)
    with (directory / "positions.csv").open() as source:
        for row in csv.DictReader(source):
            frames[float(row["time_s"])][row["car"]] = row
    return result, frames


def ranking(frame, result):
    summaries = {car["name"]: car for car in result["racers"]}
    finished = sorted(
        (name for name, row in frame.items() if int(row["finished"])),
        key=lambda name: summaries[name]["elapsed_seconds"],
    )
    running = sorted(
        (name for name, row in frame.items() if not int(row["finished"]) and not row["failure"]),
        key=lambda name: -float(frame[name]["progress_m"]),
    )
    return finished + running


def summarize(result, frames):
    names = list(frames[0.0])
    passes = 0
    previous_orders = {}
    closest_gap = float("inf")
    for frame in frames.values():
        for a, b in combinations(names, 2):
            if any(int(frame[name]["finished"]) or frame[name]["failure"] for name in (a, b)):
                continue
            gap = float(frame[a]["progress_m"]) - float(frame[b]["progress_m"])
            closest_gap = min(closest_gap, abs(gap))
            if abs(gap) >= 2.0:
                order = a if gap > 0 else b
                pair = (a, b)
                passes += previous_orders.get(pair, order) != order
                previous_orders[pair] = order
    return {
        "confirmed_position_swaps": passes,
        "closest_running_gap_m": round(closest_gap, 2),
        "finish_order": ranking(next(reversed(frames.values())), result),
        "clean_laps": sum(lap["valid"] for car in result["racers"] for lap in car["laps"]),
        "contacts": sum(car["contact_count"] for car in result["racers"]),
    }


result, frames = read_run(study / "intact")
reset_result, reset_frames = read_run(study / "memory-reset")
summary = {"intact": summarize(result, frames), "memory_reset": summarize(reset_result, reset_frames)}
for label, name in (("intact", "intact"), ("memory_reset", "memory-reset")):
    by_car = json.loads((study / name / "diagnostics.json").read_text())["cars"]
    summary[label]["pass_starts"] = sum(car["controller"].get("pass_starts", 0) for car in by_car.values())
    summary[label]["abort_room"] = sum(car["controller"].get("abort_room", 0) for car in by_car.values())
    if label == "intact":
        summary[label]["pass_or_wait_decisions"] = sum(car["pass_or_wait_cases"] for car in by_car.values())
        summary[label]["pass_or_wait_changed_without_memory"] = sum(car["pass_or_wait_changes"] for car in by_car.values())
(study / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))

ranks = {name: [] for name in frames[0.0]}
gaps = {name: [] for name in ranks}
winner = min(result["racers"], key=lambda car: car["elapsed_seconds"])
finish = {car["name"]: car["elapsed_seconds"] for car in result["racers"]}
with (study / "race-order.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("time_s", "car", "position", "gap_to_leader_m"))
    for t, frame in frames.items():
        order = ranking(frame, result)
        leader_progress = float(frame[order[0]]["progress_m"])
        for i, name in enumerate(order, 1):
            if t <= finish[name]:
                ranks[name].append((t, i))
            gap = leader_progress - float(frame[name]["progress_m"])
            if t < winner["elapsed_seconds"]:
                gaps[name].append((t, gap))
            writer.writerow((t, name, i, f"{gap:.3f}" if t < winner["elapsed_seconds"] else ""))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelcolor": "#253344",
    "xtick.color": "#253344",
    "ytick.color": "#253344",
    "axes.edgecolor": "#CAD3DE",
    "text.color": "#17283A",
    "pdf.fonttype": 42,
})
fig, (ax_rank, ax_gap) = plt.subplots(2, 1, sharex=True, figsize=(10.8, 6.8),
                                       gridspec_kw={"height_ratios": [1.15, 1]})
fig.subplots_adjust(left=0.121, right=0.878, top=0.786, bottom=0.15, hspace=0.235)
fig.text(0.119, 0.941, "Five DRQNs at Silverstone", fontsize=25, weight="bold")
fig.text(0.121, 0.892, "Three laps  /  Experiment 003, seed 825  /  LSTM memory enabled",
         fontsize=11.5, color="#41546A")
fig.text(0.121, 0.844, "Every car finished in grid order.",
         weight="bold", fontsize=11, color="#41546A")

for ax in (ax_rank, ax_gap):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E8EF", linewidth=0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_xlim(0, result["simulated_seconds"] + 6)

elapsed = 0.0
for i, lap in enumerate(winner["laps"][:-1], 2):
    elapsed += lap["seconds"]
    for ax in (ax_rank, ax_gap):
        ax.axvline(elapsed, color="#C4CEDA", linestyle=(0, (3, 4)), linewidth=1)
    ax_rank.text(elapsed + 1.5, 0.76, f"Lap {i}", color="#52667C", fontsize=9)
ax_rank.text(1.5, 0.76, "Lap 1", color="#52667C", fontsize=9)

for color, name in zip(colors, ranks, strict=True):
    xs, ys = zip(*ranks[name])
    ax_rank.step([*xs, finish[name]], [*ys, ys[-1]], where="post", color=color, linewidth=2.3)
    ax_rank.scatter(finish[name], ys[-1], s=30, color=color, zorder=3)
    ax_rank.text(result["simulated_seconds"] + 7.5, ys[-1], name, va="center", color=color,
                 fontsize=10.5, weight="bold", clip_on=False)
    distance_t, distance_m = zip(*gaps[name])
    ax_gap.plot(distance_t, distance_m, color=color, linewidth=1.65)

ax_rank.set_ylabel("Race position")
ax_rank.set_yticks([1, 2, 3, 4, 5], ["1st", "2nd", "3rd", "4th", "5th"])
ax_rank.set_ylim(5.65, 0.53)
ax_gap.set_ylabel("Gap to leader (m)")
ax_gap.set_xlabel("Simulated race time (min:sec)", labelpad=9)
ax_gap.set_ylim(bottom=-8)
ax_gap.xaxis.set_major_locator(MultipleLocator(30))
ax_gap.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value) // 60}:{int(value) % 60:02d}"))
fig.text(0.121, 0.05, "Dots mark the finish times. Gaps are shown until the leader finishes.",
         color="#52667C", fontsize=9)
for suffix in ("png", "pdf"):
    fig.savefig(study / f"race-positions.{suffix}", dpi=180, facecolor="white")
