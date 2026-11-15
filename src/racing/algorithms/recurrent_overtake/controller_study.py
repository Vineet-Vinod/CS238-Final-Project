"""Freeze new scenarios and compare the independent controller against its own earlier revision."""
import argparse
import importlib.util
import json
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

from racing.algorithms.recurrent_overtake import Defender
from racing.algorithms.recurrent_overtake.__main__ import summary, write_json
from racing.algorithms.recurrent_overtake.encounters import Scenario, baseline, run_encounter
from racing.helpers.config import ROOT

BASELINE_REVISION = 'd0b59e6'


def scenarios(seed: int = 824) -> dict[str, list[Scenario]]:
    rng = random.Random(seed)
    result: dict[str, list[Scenario]] = {}
    kinds: tuple[Defender, ...] = ('hold', 'protect_left', 'protect_right', 'reactive')
    for name, count, stations in (
        ('development_hold', 20, (200, 850, 1750, 2850, 3700, 4700, 5550)),
        ('development', 24, (200, 850, 1750, 2850, 3700, 4700, 5550)),
        ('train', 48, (200, 850, 1750, 2850, 3700, 4700, 5550)),
        ('evaluation', 48, (620, 1240, 2140, 3320, 4300, 5100)),
    ):
        types: list[Defender] = ['hold' if name == 'development_hold' else
                                 kinds[i % (3 if name == 'train' else 4)] for i in range(count)]
        rng.shuffle(types)
        result[name] = [Scenario(seed * 10000 + len(result) * 1000 + i,
                                stations[i % len(stations)] + rng.uniform(-25, 25),
                                rng.uniform(20, 32), rng.uniform(.68, .78), types[i]) for i in range(count)]
    return result


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def legacy(output: Path) -> tuple[ModuleType, ModuleType]:
    directory = output / 'legacy-source'
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('__init__.py', 'encounters.py'):
        text = subprocess.check_output(['git', 'show',
            f'{BASELINE_REVISION}:src/racing/algorithms/recurrent_overtake/{name}'], cwd=ROOT, text=True)
        if name == 'encounters.py':
            # Redirect only the controller import; shared helpers and simulator are unchanged.
            text = text.replace('from racing.algorithms.recurrent_overtake import (',
                                'from _controller_v1 import (', 1)
            # Match the physical merge metric without changing the legacy controller.
            text = text.replace('abs(driver.offset) < 0.15',
                                '(abs(driver.offset) < 0.15 and abs(attacker.state.lane - '
                                'driver.node(attacker.state.station).offset) <= 1.0)')
        (directory / name).write_text(text)
    controller = load_module('_controller_v1', directory / '__init__.py')
    collector = load_module('_encounters_v1', directory / 'encounters.py')
    return controller, collector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'development', 'evaluate'))
    parser.add_argument('--output', type=Path, default=ROOT / 'Build/racing/controller-v2')
    parser.add_argument('--legacy', action='store_true')
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'Build')
    path = args.output / 'scenarios.json'
    expected = {key: [asdict(s) for s in values] for key, values in scenarios().items()}
    if args.command == 'freeze':
        if path.exists() and json.loads(path.read_text()) != expected:
            parser.error('Existing manifest differs; choose a new output directory')
        write_json(path, expected)
        print(path)
        return
    frozen = json.loads(path.read_text())
    split = 'evaluation' if args.command == 'evaluate' else 'development_hold'
    name = ('v1' if args.legacy else 'v2') + '-' + split
    if (args.output / name / 'results.json').exists():
        parser.error('Results already exist; preserve them and choose a fresh output directory')
    if args.legacy:
        _, collector = legacy(args.output)
    episodes = []
    for i, data in enumerate(frozen[split]):
        if args.legacy:
            episode = collector.run_encounter(collector.Scenario(**data), collector.baseline('handcoded', data['seed']))
            if episode.clean_pass and abs(episode.transitions[-1].next_observation[5] * 10) > 1:
                raise RuntimeError('Legacy collector stopped before physical merge: cannot compare directly')
        else:
            episode = run_encounter(Scenario(**data), baseline('handcoded', data['seed']))
        episodes.append(episode)
        write_json(args.output / name / f'episode-{i:03d}.json', asdict(episode))
    result = {'summary': summary(episodes), 'by_defender': {
        kind: summary([e for e in episodes if e.scenario.defender == kind])
        for kind in ('hold', 'protect_left', 'protect_right', 'reactive')}}
    write_json(args.output / name / 'results.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
