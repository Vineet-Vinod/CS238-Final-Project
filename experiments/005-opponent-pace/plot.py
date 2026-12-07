"""Plot a matched slowdown trace and finish gaps for the complete race matrix."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(run, output):
    metrics = json.loads((run / "metrics.json").read_text())
    colors = {"steady90": "#225F9A", "slowdown": "#A64721", "steady70": "#397352"}
    names = {"steady90": "90% throughout", "slowdown": "90% to 70% at 60 s", "steady70": "70% throughout"}
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    fig, (trace, gaps) = plt.subplots(1, 2, figsize=(9.5, 3.85), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.12, 1]})
    trace.set_title("A   DRQN starts behind", loc="left", weight="bold")
    trace.axhline(0, color="#677788", linewidth=0.8)
    trace.axvline(60, color="#677788", linewidth=0.9, linestyle=":")
    for profile in ("steady90", "slowdown"):
        with (run / f"825-behind-{profile}" / "positions.csv").open() as source:
            rows = list(csv.DictReader(source))
        t = [float(row["time_s"]) for row in rows]
        lead = [float(row["drqn_lead_m"]) / 1000 for row in rows]
        trace.plot(t, lead, label=names[profile], color=colors[profile], linewidth=1.8)
        if profile == "slowdown":
            k = next(i for i, value in enumerate(lead) if value >= 0.002)
            trace.scatter(t[k], lead[k], s=24, color=colors[profile], zorder=3)
            trace.annotate(f"Pass at {t[k]:.0f} s", (t[k], lead[k]), xytext=(t[k]-55, 0.65),
                           arrowprops={"arrowstyle": "->", "color": "#4A5056"}, fontsize=9)
    trace.set(xlabel="Race time (s)", ylabel="DRQN lead over rival (km)")
    trace.grid(axis="y", color="#E4E7E9")
    trace.legend(frameon=False, loc="upper left", fontsize=9)
    gaps.set_title("B   Three-lap finish gaps", loc="left", weight="bold")
    groups = [(slot, profile) for slot in ("ahead", "behind") for profile in colors]
    labels = ["Ahead  ·  90%", "Ahead  ·  90% to 70%", "Ahead  ·  70%",
              "Behind  ·  90%", "Behind  ·  90% to 70%", "Behind  ·  70%"]
    gaps.axvspan(-5, 5, color="#D9E5DA", lw=0)
    gaps.axvline(0, color="#677788", linewidth=0.7)
    gaps.axhline(2.5, color="#D3D8DF", linewidth=0.8)
    for row in metrics:
        profile, seed = row["profile"], row["seed"]
        i = groups.index((row["drqn_start"], profile))
        y = i + (-0.12 if seed == 824 else 0.12)
        gaps.scatter(row["finish_gap_s"], y, color=colors[profile],
                     s=36, marker="o" if seed == 824 else "x", zorder=3)
    gaps.set(yticks=range(len(labels)), yticklabels=labels, ylim=(5.6, -0.7), xlim=(-9, 80),
             xlabel="Rival finish time minus DRQN finish time (s)")
    handles = [Line2D([], [], color="#454952", marker=m, ls="", label=f"Seed {s}")
               for s, m in ((824, "o"), (825, "x"))]
    gaps.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.04), ncol=2,
                frameon=False, fontsize=8, columnspacing=0.8, handletextpad=0.2)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"opponent-pace.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)
