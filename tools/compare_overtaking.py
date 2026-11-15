"""External system benchmark: frozen JT snapshot versus saved independent policies.

JT source is exported to ignored Build/, never added to the independent algorithm.
All systems receive identical warmup, scenarios, opponents, physical success checks and budgets.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from racing.algorithms.recurrent_overtake import ScriptedDefender, Settings, TacticalDriver
from racing.algorithms.recurrent_overtake.encounters import Scenario
from racing.algorithms.recurrent_overtake.inference import make_driver
from racing.helpers.config import ROOT, DriverConfig, RaceConfig
from racing.helpers.environment import DT, RaceEnvironment
from racing.helpers.racing_dataclasses import PolicyContext


def snapshot(revision, output):
    commit = subprocess.check_output(['git', 'rev-parse', revision], cwd=ROOT, text=True).strip()
    directory = output / 'jt'
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('__init__.py', 'policy.json', 'README.md'):
        content = subprocess.check_output(['git', 'show',
            f'{commit}:src/racing/algorithms/rl_overtake/{name}'], cwd=ROOT)
        (directory / name).write_bytes(content)
    spec = importlib.util.spec_from_file_location('jt_external', directory / '__init__.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return commit, module


def encounter(scenario, label, checkpoint, jt):
    config = RaceConfig(racers=(DriverConfig(name='attacker', algorithm='brake'),
                                DriverConfig(name='defender', algorithm='brake')),
                        seconds=8 + scenario.seconds + DT, laps=100, seed=scenario.seed,
                        fail_on_invalid=True, telemetry=False)
    with RaceEnvironment(config) as env:
        attacker, defender = env.racers
        warm = TacticalDriver(attacker.simulator, Settings(version=1, pace=scenario.pace, headway=0.65, lateral_speed=1.5, pass_offset=3.0))
        attacker.driver = warm
        defender.driver = ScriptedDefender(defender.simulator, scenario.defender, scenario.pace)
        for racer, station in ((attacker, scenario.station), (defender, scenario.station + scenario.gap)):
            racer.state = racer.simulator.reset(station, warm.node(station).offset)
        for _ in range(8 * 120):
            env.step()
            if attacker.failure or defender.failure:
                raise RuntimeError('Common warmup failed: ' + str(asdict(scenario)))
        warmup_states = [asdict(r.state) for r in env.racers]
        if label.startswith('jt'):
            parameters = {'attack_pace': .9, 'pass_pace': .9, 'pace': .89} if label == 'jt-capped' else {}
            options = jt.Options(warmup_laps=0, policy_path=jt.DEFAULT_POLICY_PATH, **parameters)
            driver = jt.RLOvertakingDriver(warm.policy, warm.plan, attacker.simulator.tuning(), options)
            driver.reset_episode(attacker.state.station, force_launched=True)
            initial_table = json.dumps(driver.q_policy.table, sort_keys=True)
        else:
            context = PolicyContext('attacker', scenario.seed, attacker.state.lap_length, env.track, config.data)
            driver = make_driver(context, {'checkpoint': str(checkpoint)})
        attacker.driver = driver
        start = env.steps
        origin = attacker.distance - defender.distance
        contact = off_track = any_pass = merged = False
        clearance_seconds = None
        while not env.done:
            env.step()
            contact |= any(r.contacts or r.state.barrier_contact for r in env.racers)
            off_track |= any(not r.state.on_track or r.state.invalid for r in env.racers)
            active = not any(r.failure or r.finished for r in env.racers)
            lead = attacker.distance - defender.distance - scenario.gap
            if lead >= 9 and active:
                any_pass = True
                if clearance_seconds is None:
                    clearance_seconds = (env.steps - start) * DT
            # Shared physical merge criterion, independent of either controller's internal target.
            lane_error = abs(attacker.state.lane - warm.node(attacker.state.station).offset)
            merged = active and lead >= 9 and lane_error <= 1.0
            if merged or any(r.failure for r in env.racers):
                break
        if label.startswith('jt') and json.dumps(driver.q_policy.table, sort_keys=True) != initial_table:
            raise RuntimeError('JT inference changed the Q table')
        return {'scenario': asdict(scenario), 'label': label, 'warmup_states': warmup_states,
                'clean_clearance': any_pass and not contact and not off_track,
                'clean_merge': merged and not contact and not off_track, 'any_pass': any_pass,
                'contact': bool(contact), 'off_track': off_track,
                'relative_gain': attacker.distance - defender.distance - origin,
                'seconds': (env.steps - start) * DT, 'clearance_seconds': clearance_seconds,
                'failures': [r.failure for r in env.racers],
                'final_lane_error': lane_error, 'final_lead': lead}


def summarize(episodes):
    n = len(episodes)
    return {'count': n, **{key: sum(e[key] for e in episodes) for key in
                            ('clean_clearance', 'clean_merge', 'any_pass', 'contact', 'off_track')},
            'mean_relative_gain': sum(e['relative_gain'] for e in episodes) / max(1, n),
            'mean_seconds': sum(e['seconds'] for e in episodes) / max(1, n)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', default='origin/feat/rl-overtake')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'Build/racing/recurrent_overtake/pilot/scenarios.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint-root', type=Path, default=ROOT / 'Build/racing/recurrent_overtake')
    parser.add_argument('--seeds', type=int, nargs=2, default=(238, 239))
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'Build')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'summary.json').exists():
        parser.error('Choose a fresh output directory')
    commit, jt = snapshot(args.revision, args.output)
    manifest_bytes = args.manifest.read_bytes()
    (args.output / 'scenarios.json').write_bytes(manifest_bytes)
    scenarios = [Scenario(**s) for s in json.loads(manifest_bytes)['evaluation']]
    root = args.checkpoint_root
    policies = [('jt-capped', None), ('jt-default', None)]
    for seed, suffix in ((args.seeds[0], ''), (args.seeds[1], f'-seed{args.seeds[1]}')):
        for model in ('dqn', 'drqn'):
            policies.append((f'{model}-{seed}', root / f'pilot-{model}{suffix}-200/checkpoint.pt'))
    results = {}
    for label, checkpoint in policies:
        episodes = []
        for i, scenario in enumerate(scenarios):
            episode = encounter(scenario, label, checkpoint, jt)
            episodes.append(episode)
            directory = args.output / label
            directory.mkdir(exist_ok=True)
            (directory / f'episode-{i:03d}.json').write_text(json.dumps(episode, indent=2) + '\n')
        results[label] = {'summary': summarize(episodes), 'by_defender': {
            kind: summarize([e for e in episodes if e['scenario']['defender'] == kind])
            for kind in ('hold', 'protect_left', 'protect_right', 'reactive')}}
        print(label, results[label]['summary'], flush=True)
    # Every evaluated controller starts from byte-for-byte identical physical warmup states.
    for i in range(len(scenarios)):
        states = [json.loads((args.output / label / f'episode-{i:03d}.json').read_text())['warmup_states']
                  for label, _ in policies]
        if any(s != states[0] for s in states[1:]):
            raise RuntimeError('Warmup states differed across policies')
    output = {'jt_revision': commit, 'jt_policy_sha256': hashlib.sha256(jt.DEFAULT_POLICY_PATH.read_bytes()).hexdigest(),
              'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
              'success': '9m clearance; clean merge additionally requires actual lane within 1m of saved line',
              'pace': 'ours maximum 0.9 with built-in offset slowdown; JT capped attack/pass 0.9 safe 0.89; '
                      'JT default attack 1.0 pass 0.975 safe 0.95',
              'results': results}
    (args.output / 'summary.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
