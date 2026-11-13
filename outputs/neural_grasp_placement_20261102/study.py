"""Fixed-cohort neural grasp/placement comparison; no PPO optimization."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from controller.grasp_network import Generator
from environment.config import load_yaml
from rl.env import ResidualEnv
from rl.grasp_learning import GraspLearner
from rl.training import load_agent

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'supervised_grasp_generation_20261101'
RUN = Path('runs/production_fresh_staged_20261102d')
CHECKPOINT = RUN/'checkpoints/final_step_000050176'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda v:
        v.tolist() if isinstance(v, (np.ndarray, torch.Tensor)) else v.item()))


def setup():
    global ENVIRONMENT, CONTROLLER, CONFIG, ACTOR, NORMALIZER
    torch.set_num_threads(1)
    protocol = json.loads((OLD/'paired_protocol.json').read_text())
    ENVIRONMENT = deepcopy(protocol['environment'])
    ENVIRONMENT['viewer']['mode'] = 'off'
    CONTROLLER = load_yaml('configs/controller.yaml')
    CONTROLLER['planning_checks'] = False
    CONTROLLER['acquisition']['verification'] = False
    CONFIG = json.loads((RUN/'configuration.json').read_text())
    CONFIG['grasp_generator']['model']['predict_placement'] = True
    ACTOR, NORMALIZER = load_agent(CHECKPOINT,
        lambda: ResidualEnv(ENVIRONMENT, CONTROLLER, CONFIG))


def execute(case, network, collect=False, baseline=False):
    environment, controller = ENVIRONMENT, deepcopy(CONTROLLER)
    if baseline:
        environment = load_yaml(RUN/'configs/environment.yaml')
        environment['viewer']['mode'] = 'off'
        controller['planning_checks'] = True
        controller['acquisition']['verification'] = True
    env = ResidualEnv(environment, controller, CONFIG, case=case,
                      grasp_network=network, collect_grasps=collect, learned_force=not baseline)
    started = time.perf_counter()
    stable = longest = 0.
    limits = ENVIRONMENT['evaluation']
    try:
        observation, _ = env.reset(seed=int(case['seed']))
        preparation = time.perf_counter()-started
        while True:
            action = (np.zeros(14, dtype=np.float32) if baseline else
                      ACTOR.predict(NORMALIZER.normalize_obs(observation), deterministic=True)[0])
            observation, _, terminated, truncated, info = env.step(action)
            feedback = env.grasp_feedback
            # Destination support alone does not distinguish a table-resting
            # object from an airborne one. This extra metric never scores task success.
            relations = env.scene.observe()['relations']
            secure = (not (relations['floor'] or relations['container']) and np.all(feedback['inner_load'] > 0.)
                and np.linalg.norm(feedback['relative_velocity'][:3]) <= limits['linear_speed']
                and np.linalg.norm(feedback['relative_velocity'][3:]) <= limits['angular_speed']
                and info['metrics']['tilt_degrees'] <= limits['upright_degrees'])
            stable = stable+CONFIG['episode']['time_step'] if secure else 0.
            longest = max(longest, stable)
            if terminated or truncated:
                example = info.pop('grasp_example', None)
                info['secure_airborne_seconds'] = longest
                info['secure_airborne_hold'] = longest >= limits['stable_seconds']
                info['qualified_success'] = bool(info['success'] and info['secure_airborne_hold'])
                return dict(case=case, result=info, seconds=time.perf_counter()-started,
                    preparation_seconds=preparation,
                    placement_source=(env.controller.placement_report.get('source', 'analytical')
                                      if env.controller else None)), example
    finally:
        env.close()


def collect(case):
    output = ROOT/'wrist_labels'/f"{case['seed']}.npz"
    if output.with_suffix('.json').exists():
        return json.loads(output.with_suffix('.json').read_text())
    key = json.dumps([case['object_type'], case['object_dimensions']], sort_keys=True)
    reserved = {json.dumps([c['object_type'], c['object_dimensions']], sort_keys=True)
                for c in json.loads((OLD/'paired/test/baseline_successful_scenes.json').read_text())['cases']}
    if key in reserved:
        raise ValueError('Benchmark geometry must never enter training')
    report, example = execute(case, None, collect=True, baseline=True)
    report['usable'] = example is not None
    if example is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, points=example[0], context=example[1], target=example[2])
    write(output.with_suffix('.json'), report)
    return report


def train():
    torch.set_num_threads(1)
    config = load_yaml('configs/rl.yaml')['grasp_generator']
    config['model']['predict_placement'] = True
    config['buffer_capacity'] = 128
    learner = GraspLearner(config, 20261102)
    files = json.loads((ROOT/'training_files.json').read_text())
    for filename, checksum in files.items():
        path = Path(filename)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum
        with np.load(path) as label:
            learner.complete(tuple(label[k] for k in ('points', 'context', 'target')), True)
    if len(learner.buffer) < config['baseline_successes']:
        raise ValueError('Baseline pretraining success target has not been reached')
    learner.prepare_pretraining()
    learner.phase = 'pretraining'
    started = time.perf_counter()
    learner.update(epochs=config['pretrain_epochs'])
    learner.finish_pretraining()
    learner.phase = 'ready'
    learner.save(ROOT/'extended.pt')
    families = Counter(json.loads(Path(f).with_suffix('.json').read_text())['case']['object_type'] for f in files)
    write(ROOT/'training.json', dict(examples=len(learner.buffer), epochs=learner.epochs,
        seconds=time.perf_counter()-started, config=config, families=dict(families)))


def evaluate(job):
    name, case = job
    output = ROOT/'evaluation'/name/f"{case['seed']}.json"
    if output.exists():
        return json.loads(output.read_text())
    path = {'original': OLD/'generator.pt', 'current': CHECKPOINT/'grasp_generator.pt',
            'extended': ROOT/'extended.pt'}[name]
    saved = torch.load(path, map_location='cpu', weights_only=True)
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    report, _ = execute(case, network)
    report['generator_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['collect', 'train', 'evaluate', 'summarize'])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--models', nargs='+', choices=['original', 'current', 'extended'],
                        default=['original', 'current', 'extended'])
    parser.add_argument('--cases', type=Path, help='Optional training-only collection case file')
    args = parser.parse_args()
    if args.stage == 'train':
        train()
        return
    if args.stage == 'summarize':
        summary = {}
        cases = json.loads((ROOT/'protocol.json').read_text())['cases']
        for name in ('original', 'current', 'extended'):
            rows = [json.loads(p.read_text()) for p in (ROOT/'evaluation'/name).glob('*.json')]
            assert len(rows) == 50 and {r['case']['seed'] for r in rows} == {c['seed'] for c in cases}
            summary[name] = dict(count=len(rows), successes=sum(r['result']['success'] for r in rows),
                secure_holds=sum(r['result']['secure_airborne_hold'] for r in rows),
                task_with_quiet_hold=sum(r['result']['qualified_success'] for r in rows),
                planning_failures=sum(not r['result']['plan_available'] for r in rows),
                by_family={family: dict(count=sum(r['case']['object_type']==family for r in rows),
                    successes=sum(r['result']['success'] for r in rows if r['case']['object_type']==family))
                    for family in sorted({r['case']['object_type'] for r in rows})},
                seconds=sum(r['seconds'] for r in rows))
            summary[name]['median_preparation_seconds'] = float(np.median([r['preparation_seconds'] for r in rows]))
        summary['extended_qualifies'] = summary['extended']['successes'] >= 45
        write(ROOT/'summary.json', summary)
        print(summary, flush=True)
        return
    if args.stage == 'collect':
        jobs = (json.loads(args.cases.read_text()) if args.cases else
                [r['case'] for r in torch.load(RUN/'bootstrap/force_teacher.pt',
                                             weights_only=True, map_location='cpu')])
        function = collect
    else:
        cases = json.loads((OLD/'paired/test/baseline_successful_scenes.json').read_text())['cases']
        jobs = [(name, c) for c in cases for name in args.models]
        function = evaluate
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        futures = [pool.submit(function, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            print(index, '/', len(jobs), row['case']['object_type'], row['result']['success'],
                  row['result'].get('error', ''), flush=True)


if __name__ == '__main__':
    main()
