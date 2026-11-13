"""Expand data, pretrain from scratch, benchmark, then train a fresh PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from environment.config import load_yaml
from rl.env import ResidualEnv
from rl.force_learning import teacher_episode
from rl.grasp_learning import GraspLearner
from rl.splits import prepare_validation_cases
from rl.training import train, load_agent, training_provenance
from outputs.neural_grasp_placement_20261102 import study as reference

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'neural_grasp_placement_20261102'
REFERENCE = Path('runs/production_fresh_staged_20261102d/checkpoints/final_step_000050176')
PPO_RUN = Path('runs/extended76_fresh_ppo_20261103')
write = reference.write


def settings():
    path = ROOT/'settings.json'
    if not path.exists():
        environment = load_yaml('configs/environment.yaml')
        environment['viewer']['mode'] = 'off'
        controller = load_yaml('configs/controller.yaml')
        controller['planning_checks'] = False
        controller['acquisition']['verification'] = False
        controller['analytical_placement_search'] = False
        config = load_yaml('configs/rl.yaml')
        config['grasp_generator'].update(source='neural', baseline_successes=76,
            baseline_max_episodes=304, pretrain_epochs=3000, resume=None)
        config['grasp_generator']['model']['predict_placement'] = True
        # Only the post-update final PPO evaluation, not another one in its last rollout.
        config['validation']['every_steps'] = config['total_timesteps']+config['ppo']['n_steps']
        write(path, dict(environment=environment, controller=controller, rl=config, expansion_seed=20261103))
    return json.loads(path.read_text())


def collect_one(job):
    index, seed = job
    path = ROOT/'expansion'/f'{index:05d}.json'
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    s = settings()
    controller = deepcopy(s['controller'])
    controller['analytical_placement_search'] = True
    env = ResidualEnv(s['environment'], controller, s['rl'], collect_grasps=True, learned_force=False)
    started = time.perf_counter()
    try:
        observation, _ = env.reset(seed=seed)
        info, effort = teacher_episode(env, observation)
        example = info.pop('grasp_example', None)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(effort, path.with_suffix('.pt'))
        if example is not None:
            np.savez_compressed(path.with_suffix('.npz'), points=example[0], context=example[1], target=example[2])
        row = dict(index=index, seed=seed, case=env.case, usable=example is not None,
            success=info['success'], label=info.get('grasp_label'), error=info.get('error'),
            placement_source=env.controller.placement_report.get('source', 'analytical') if env.controller else None,
            seconds=time.perf_counter()-started)
        write(path, row)
        return row
    finally:
        env.close()


def expand():
    s = settings()
    original = json.loads((PREVIOUS/'training_files.json').read_text())
    files = list(original)
    initial = len(files)
    budget = s['rl']['grasp_generator']['baseline_max_episodes']
    seeds = np.random.default_rng(s['expansion_seed']).integers(0, 2**32, size=budget).tolist()
    done = 0
    # Two bounded in-flight episodes; no long queue of unnecessary simulations.
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending = {i:pool.submit(collect_one, (i, seeds[i])) for i in range(2)}
        for i in range(budget):
            row = pending.pop(i).result()
            done = i+1
            if row['usable']:
                files.append(str((ROOT/'expansion'/f'{i:05d}.npz').relative_to(Path.cwd())))
            write(ROOT/'data.json', dict(initial=initial, count=len(files), expansion_episodes=done,
                expansion_seed=s['expansion_seed'], analytical_placement_search=True,
                planning_checks=False, acquisition_verification=False, files=files))
            print(f"Collection: {len(files)}/76 usable examples, {done} new episodes; "
                  f"{row['case']['object_type']}: {row['label']}", flush=True)
            if len(files) >= 76:
                for future in pending.values():
                    future.cancel()
                break
            next_index = i+2
            if next_index < budget:
                pending[next_index] = pool.submit(collect_one, (next_index, seeds[next_index]))
    if len(files) != 76:
        raise RuntimeError(f'Collection budget reached: {len(files)}/76 successes; data preserved')
    # Compact force examples, not full episodes, initialize the fresh PPO force branch.
    efforts = torch.load(REFERENCE.parent.parent/'bootstrap/force_teacher.pt', weights_only=True, map_location='cpu')
    efforts += [torch.load(ROOT/'expansion'/f'{i:05d}.pt', weights_only=True, map_location='cpu') for i in range(done)]
    (ROOT/'bootstrap').mkdir(exist_ok=True)
    torch.save(efforts, ROOT/'bootstrap/force_teacher.pt')


def pretrain():
    torch.set_num_threads(1)
    s = settings()
    data = json.loads((ROOT/'data.json').read_text())
    target = s['rl']['grasp_generator']['baseline_successes']
    epochs = s['rl']['grasp_generator']['pretrain_epochs']
    assert data['count'] == target and len(data['files']) == target
    learner = GraspLearner(s['rl']['grasp_generator'], s['rl']['seed'])
    for filename in data['files']:
        with np.load(filename) as sample:
            learner.complete(tuple(sample[k] for k in ('points', 'context', 'target')), True)
    learner.baseline_successes = target
    learner.baseline_attempts = data.get('attempts', 35+data['expansion_episodes'])
    learner.prepare_pretraining()
    learner.phase = 'pretraining'
    def progress():
        if learner.epochs % 100 == 0:
            print(f'Generator pretraining: {learner.epochs}/{epochs} epochs', flush=True)
            learner.save(ROOT/'bootstrap/grasp_generator_partial.pt')
    learner.update(epochs, checkpoint=progress)
    learner.finish_pretraining()
    learner.phase = 'ready'
    learner.save(ROOT/'bootstrap/grasp_generator.pt')
    write(ROOT/'pretraining.json', dict(epochs=learner.epochs, examples=len(learner.buffer),
        seed=s['rl']['seed'], initialization='random; no previous network weights',
        optimizer_steps=learner.updates))


def setup_reference(checkpoint):
    torch.set_num_threads(1)
    s = settings()
    protocol = json.loads((reference.OLD/'paired_protocol.json').read_text())
    reference.ENVIRONMENT = protocol['environment']
    reference.ENVIRONMENT['viewer']['mode'] = 'off'
    reference.CONTROLLER, reference.CONFIG = s['controller'], s['rl']
    reference.ACTOR, reference.NORMALIZER = load_agent(REFERENCE,
        lambda: ResidualEnv(reference.ENVIRONMENT, reference.CONTROLLER, reference.CONFIG))
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    global NETWORK
    NETWORK = reference.Generator(saved['config']).eval()
    NETWORK.load_state_dict(saved['state'])


def benchmark_one(job):
    stage, case = job
    path = ROOT/stage/f"{case['seed']}.json"
    if path.exists():
        return json.loads(path.read_text())
    row, _ = reference.execute(case, NETWORK)
    write(path, row)
    return row


def benchmark(stage):
    checkpoint = (ROOT/'bootstrap/grasp_generator.pt' if stage=='before' else
                  PPO_RUN/'checkpoints/final_step_000050176/grasp_generator.pt')
    cases = json.loads((reference.OLD/'paired/test/baseline_successful_scenes.json').read_text())['cases']
    with ProcessPoolExecutor(max_workers=2, initializer=setup_reference, initargs=(checkpoint,)) as pool:
        rows = []
        for row in pool.map(benchmark_one, [(stage,c) for c in cases]):
            rows.append(row)
            print(f"Generator {stage}: {sum(r['result']['success'] for r in rows)}/{len(rows)}", flush=True)
    write(ROOT/f'{stage}_summary.json', dict(count=50, successes=sum(r['result']['success'] for r in rows)))


def ppo():
    torch.set_num_threads(1)
    s = settings()
    config, environment, controller = s['rl'], s['environment'], s['controller']
    config['grasp_generator']['resume'] = str((ROOT/'bootstrap/grasp_generator.pt').relative_to(Path.cwd()))
    paths = {}
    for name, value in [('environment', environment), ('controller', controller), ('rl', config)]:
        path = ROOT/'configs'/f'{name}.yaml'
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(value, sort_keys=False))
        paths[name] = path.relative_to(Path.cwd())
    learner = GraspLearner(config['grasp_generator'], config['seed'])
    output = train(lambda: ResidualEnv(environment, controller, config, grasp_network=learner.network,
        collect_grasps=True), config, PPO_RUN, make_eval_env=lambda case:
        ResidualEnv(environment, controller, config, case=case, grasp_network=learner.network),
        evaluation_cases=prepare_validation_cases(environment, config), grasp_learner=learner,
        config_paths=paths,
        provenance=training_provenance(environment, controller, config))
    write(ROOT/'ppo.json', dict(output=str(output), initialization='fresh PPO; new generator pretraining only'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['expand','pretrain','before','ppo','after','all'])
    args = parser.parse_args()
    settings()
    stages = ['expand','pretrain','before','ppo','after'] if args.stage=='all' else [args.stage]
    for stage in stages:
        write(ROOT/'status.json', dict(status='running', stage=stage))
        if stage in ('before','after'):
            benchmark(stage)
        else:
            {'expand':expand,'pretrain':pretrain,'ppo':ppo}[stage]()
        write(ROOT/'status.json', dict(status='complete', stage=stage))


if __name__ == '__main__':
    main()
