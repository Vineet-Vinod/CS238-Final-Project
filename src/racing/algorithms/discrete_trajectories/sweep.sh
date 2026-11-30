#!/usr/bin/env bash
set -euo pipefail
output_root="${DISCRETE_SWEEP_OUTPUT:-Build/discrete-racing/sweep-$(date +%Y%m%d-%H%M%S)}"
seconds="${DISCRETE_SWEEP_SECONDS:-180}"
for count in 25 50 100 200; do
    uv run --no-sync task discrete --trajectories "$count" --racers 12 --laps 1 --seconds "$seconds" --output "$output_root/lines-$count"
done
uv run --no-sync task discrete --fixed --racers 12 --laps 1 --seconds "$seconds" --output "$output_root/fixed"
uv run --no-sync task discrete --seed 19 --racers 12 --laps 1 --seconds "$seconds" --output "$output_root/seed-19"
uv run --no-sync task discrete --racers 16 --synchronized --seconds 20 --output "$output_root/stress-100"
