"""Three-lap races with frozen DRQNs and a scripted, traffic-aware pace rival."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import DT, RaceEnvironment


PROFILES = {"steady90": (0.90, 0.90), "slowdown": (0.90, 0.70), "steady70": (0.70, 0.70)}
SWITCH_STEP = round(60 / DT)


def run_case(case):
    output, seed, slot, profile = case
    initial, final = PROFILES[profile]
    checkpoint = Path(f"Build/racing/003-defender-decision-weight/drqn-{seed}/checkpoint.pt")
    car = DriverConfig(name="DRQN", algorithm="racing.algorithms.recurrent_overtake.inference:make_driver",
                       parameters={"checkpoint": str(checkpoint)})
    rival = DriverConfig(name="Rival", algorithm="follow_line", parameters={"pace": initial})
    directory = output / f"{seed}-{slot}-{profile}"
    directory.mkdir()
    config = RaceConfig(racers=(car, rival) if slot == "ahead" else (rival, car),
                        grid="staggered", laps=3, output=directory)
    (directory / "config.json").write_text(config.model_dump_json(indent=2) + "\n")
    with RaceEnvironment(config) as race, (directory / "positions.csv").open("w", newline="") as file:
        by_name = {r.name: r for r in race.racers}
        ai, proxy = by_name["DRQN"], by_name["Rival"]
        assert not ai.driver.selector.network.training and ai.driver.selector.epsilon == 0
        assert seed == ai.driver.selector.training["config"]["seed"]
        length = ai.state.lap_length
        offset = (ai.state.station - proxy.state.station + length / 2) % length - length / 2
        order = 1 if offset > 0 else -1
        passes = {"DRQN": 0, "Rival": 0}
        writer = csv.writer(file)
        writer.writerow(["time_s", "drqn_lead_m", "drqn_speed_mps", "rival_speed_mps", "rival_pace"])
        def sample(gap):
            writer.writerow([round(race.steps * DT, 4), round(gap, 4),
                             round(ai.state.speed, 4), round(proxy.state.speed, 4), proxy.driver.pace])

        sample(offset)
        while not race.done:
            if race.steps == SWITCH_STEP:
                proxy.driver.pace = final
            race.step()
            if any(r.failure or r.finished for r in race.racers):
                continue
            gap = offset + ai.distance - proxy.distance
            if abs(gap) >= 2:
                new_order = 1 if gap > 0 else -1
                if new_order != order:
                    passes["DRQN" if gap > 0 else "Rival"] += 1
                    order = new_order
            if race.steps % 12 == 0:
                sample(gap)
        result = race.result()
        (directory / "result.json").write_text(result.model_dump_json(indent=2) + "\n")
        both_finished = ai.finished and proxy.finished
        delta = proxy.elapsed - ai.elapsed if both_finished else None
        summary = dict(seed=seed, drqn_start=slot, profile=profile, initial_gap_m=offset,
                       checkpoint_sha256=hashlib.sha256((ROOT / checkpoint).read_bytes()).hexdigest(),
                       both_finished=both_finished, finish_gap_s=delta,
                       within_5s=both_finished and abs(delta) < 5, contact=bool(ai.contacts or proxy.contacts),
                       drqn_passes=passes["DRQN"], rival_passes=passes["Rival"],
                       drqn_laps=[lap.seconds for lap in ai.laps], rival_laps=[lap.seconds for lap in proxy.laps],
                       invalid_laps=sum(not lap.valid for r in race.racers for lap in r.laps),
                       controller=ai.driver.diagnostics)
        print(seed, slot, profile, "finish gap", delta, "contact", summary["contact"], flush=True)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cases = list(product([args.output], [824, 825], ["ahead", "behind"], PROFILES))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        summaries = list(pool.map(run_case, cases))
    (args.output / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n")
