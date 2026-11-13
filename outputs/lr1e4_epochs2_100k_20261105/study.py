"""Two fresh matched PPO trials; four exact checkpoints each, same100 scenes."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'standard76_fresh_20261104'
CASES = SOURCE / 'test100/cases.json'
STEPS = (25000, 50000, 75000, 100000)
ARMS = ('control', 'corrected')


def locations(arm):
    return ROOT / arm, Path('runs') / f'lr1e4_epochs2_{arm}100k_20261105'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(arm):
    output, run = locations(arm)
    output.mkdir(parents=True, exist_ok=True)
    bootstrap = output / 'bootstrap'
    bootstrap.mkdir(exist_ok=True)
    for name in ('grasp_generator.pt', 'force_teacher.pt'):
        destination = bootstrap / name
        if not destination.exists():
            copyfile(SOURCE / 'bootstrap' / name, destination)
        assert sha(destination) == sha(SOURCE / 'bootstrap' / name)
    settings = json.loads((SOURCE / 'settings.json').read_text())
    config = settings['rl']
    config['experiment'].update(name=run.name, run_id=run.name)
    config['total_timesteps'] = 100000
    config['ppo'].update(learning_rate=1e-4, n_epochs=2)
    config['checkpoint_every_steps'] = 25000
    config['validation'].update(episodes=100, every_steps=101376)
    config['grasp_generator']['resume'] = str(bootstrap / 'grasp_generator.pt')
    config['test'].update(episodes=100, seed=96001,
        policy=str(run / 'checkpoints/step_000100000'), output=str(output / 'test100_step100000'))
    path = output / 'settings.json'
    if path.exists():
        assert json.loads(path.read_text()) == settings
    path.write_text(json.dumps(settings, indent=2))
    copyfile(CASES, output / 'cases.json')
    copyfile(SOURCE / 'force_data.json', output / 'force_data.json')
    return settings


def validate():
    from rl.config import validate_config
    from rl.splits import digest
    settings = [prepare(arm) for arm in ARMS]
    for item in settings:
        validate_config(item['rl'])
        assert item['rl']['seed'] == 42
        assert item['rl']['ppo']['n_steps'] == 1024 and item['rl']['ppo']['batch_size'] == 256
        assert item['rl']['force_learning']['steps'] == 12288
        assert not item['controller']['planning_checks']
        assert not item['controller']['acquisition']['verification']
        assert not item['controller']['analytical_placement_search']
    canonical = deepcopy(settings)
    for item in canonical:
        item['rl'].pop('experiment')
        item['rl']['grasp_generator'].pop('resume')
        for key in ('policy', 'output'):
            item['rl']['test'].pop(key)
    assert canonical[0] == canonical[1]
    cases = json.loads(CASES.read_text())
    assert len(cases) == 100 and {c['seed'] for c in cases} == set(range(96001, 96101))
    protocol = dict(arms=list(ARMS), seed=42, ppo_learning_rate=1e-4, ppo_epochs=2,
        requested_steps_per_arm=100000, final_whole_rollout_steps=100352,
        evaluated_checkpoints=list(STEPS), cases=100, case_sha256=digest(cases),
        initialization='Fresh PPO and optimizer; same baseline-pretrained generator and baseline teacher data',
        force_warmup_learning_rate=3e-4, force_stage_steps=12288,
        generator_online_updates=False, neural_proposals=1,
        only_between_arm_change='Object-aware final open-hand approach path in corrected arm',
        checkpoint_timing='Exact step snapshots during collection, before the next PPO update; final100352 retained separately',
        evaluation='After both uninterrupted training runs; deterministic, sequential, no weight averaging',
        corrected_approach_sha256=sha(ROOT.parent / 'learning_decline_20261105/approach.py'),
        production_changes=False)
    (ROOT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(json.dumps(protocol), flush=True)


def train(arm):
    import torch
    from controller.grasp_network import Generator
    from rl import force_learning, training
    import rl.env as adapter
    from rl.callbacks import TrainingCallback, isolated_randomness, save_policy_bundle
    from outputs.acquisition_units_fresh_20261103 import run as runner
    from outputs.force_features_fresh_20261104 import run as reference
    from outputs.force_features_fresh_20261104.policy import LearningForcePolicy
    from outputs.force_features_fresh_20261104.reward import grasp_objective
    from outputs.learning_decline_20261105.approach import SafeApproachEnv

    torch.set_num_threads(1)
    output, run = locations(arm)
    assert not run.exists(), f'Preserve existing run: {run}'
    prepare(arm)
    runner.ROOT, reference.ROOT, reference.RUN = output, output, run
    original_fit, original_start = force_learning.fit_force, TrainingCallback._on_training_start
    original_build, original_generate = training.build_agent, Generator.generate
    original_environment = runner.TrainingEnv

    class CorrectedTrainingEnv(original_environment, SafeApproachEnv):
        pass

    def build(*args, **kwargs):
        model, env = original_build(*args, **kwargs)
        assert model.num_timesteps == 0 and not model.policy.optimizer.state
        assert model.learning_rate == 1e-4 and model.n_epochs == 2
        return model, env

    def fit(model, episodes, **kwargs):
        assert not {e['seed'] for e in episodes} & set(range(96001, 96101))
        # PPO's requested rate changes; retain the common supervised warm-up.
        requested = model.learning_rate
        model.learning_rate = 3e-4
        try:
            report = original_fit(model, episodes, **kwargs)
        finally:
            model.learning_rate = requested
        model.policy.set_learning_stage('force')
        assert all(p.requires_grad for p in model.policy.force_net.parameters())
        assert all(group['lr'] == 1e-4 for group in model.policy.optimizer.param_groups)
        return report

    def start(callback):
        original_start(callback)
        policy = callback.model.policy
        fingerprint = hashlib.sha256()
        for key, value in sorted(policy.state_dict().items()):
            fingerprint.update(key.encode())
            fingerprint.update(value.detach().cpu().numpy().tobytes())
        initialization = dict(policy_sha256=fingerprint.hexdigest(), fresh_ppo=True,
            steps=callback.model.num_timesteps, learning_rate=callback.model.learning_rate,
            optimizer_lr=[group['lr'] for group in policy.optimizer.param_groups],
            epochs=callback.model.n_epochs, force_features_trainable=True)
        other = locations('control')[0] / 'initialization.json'
        if arm == 'corrected':
            assert initialization == json.loads(other.read_text()), 'Matched initialization changed'
        (output / 'initialization.json').write_text(json.dumps(initialization, indent=2))
        with isolated_randomness():
            save_policy_bundle(callback.model, callback.training_env,
                               run / 'checkpoints/initial_step_000000000', 'fresh_initialization')
        print('Fresh initialization:', json.dumps(initialization), flush=True)

    with patch.object(training, 'build_agent', build), \
            patch.object(training, 'LoggedPPO', reference.PhasePPO), \
            patch.object(force_learning, 'fit_force', fit), \
            patch.object(adapter, 'grasp_objective', grasp_objective), \
            patch.object(TrainingCallback, '_on_training_start', start), \
            patch.object(TrainingCallback, '_evaluate', lambda *a, **k: None), \
            patch.object(runner, 'TrainingEnv', CorrectedTrainingEnv if arm == 'corrected' else original_environment), \
            patch.object(Generator, 'generate', lambda self, p, c, n: original_generate(self, p, c, 1)):
        runner.train(policy_class=LearningForcePolicy, extra_provenance=dict(
            study_protocol=str(ROOT / 'protocol.json'), corrected_approach=arm == 'corrected',
            reward_implementation=grasp_objective.__module__+'.'+grasp_objective.__name__,
            force_feature_learning='First12288 PPO steps; thereafter frozen features and trainable gripping readout',
            initialization='Fresh PPO and optimizer; baseline-only supervised grip warmup repeated',
            force_warmup_learning_rate=3e-4, checkpoint_averaging=False,
            evaluations_deferred=True, evaluation_scenes=100))
    for step in STEPS:
        manifest = json.loads((run / f'checkpoints/step_{step:09d}/manifest.json').read_text())
        assert manifest['status'] == 'complete' and manifest['actual_timesteps'] == step
    manifest = json.loads((run / 'manifest.json').read_text())
    config = json.loads((output / 'settings.json').read_text())['rl']
    requested, rollout = config['total_timesteps'], config['ppo']['n_steps']
    expected = ((requested + rollout - 1) // rollout) * rollout
    assert manifest['status'] == 'complete' and manifest['actual_timesteps'] == expected


def evaluate(arm, step):
    import torch
    from controller.grasp_network import Generator
    from outputs.mug_clean_fresh_20261103 import snapshot_eval
    from outputs.learning_decline_20261105.approach import SafeApproachEnv
    torch.set_num_threads(1)
    output, run = locations(arm)
    checkpoint = run / f'checkpoints/step_{step:09d}'
    saved = torch.load(checkpoint / 'grasp_generator.pt', weights_only=True)
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    original = Generator.generate
    environment = SafeApproachEnv if arm == 'corrected' else snapshot_eval.ResidualEnv
    with patch.object(snapshot_eval, 'ResidualEnv', environment), \
            patch.object(Generator, 'generate', lambda self, p, c, n: original(self, p, c, 1)):
        snapshot_eval.evaluate(run, json.loads(CASES.read_text()), output / f'test100_step{step:06d}',
                              f'{arm}_{step}', network, checkpoint=checkpoint)


def all_stages():
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'}
    # Release validation imports before launching the memory-heavy worker.
    subprocess.run([sys.executable, '-m', __spec__.name, 'validate'], check=True, env=env)
    stages = [('train', arm) for arm in ARMS]
    stages += [('evaluate', arm, str(step)) for step in STEPS for arm in ARMS]
    completed = []
    for arguments in stages:
        status = dict(status='running', current=list(arguments), completed=completed)
        (ROOT / 'status.json').write_text(json.dumps(status, indent=2))
        log = ROOT / ('_'.join(arguments) + '.log')
        print('Starting', ' '.join(arguments), 'log:', log, flush=True)
        with log.open('w', encoding='utf-8') as stream:
            child = subprocess.Popen([sys.executable, '-m', __spec__.name, *arguments],
                                     stdout=stream, stderr=subprocess.STDOUT, env=env)
            status['worker_pid'] = child.pid
            (ROOT / 'status.json').write_text(json.dumps(status, indent=2))
            try:
                code = child.wait()
            except BaseException:
                child.terminate()
                child.wait()
                raise
        if code:
            status.update(status='failed', returncode=code, log=str(log))
            (ROOT / 'status.json').write_text(json.dumps(status, indent=2))
            raise RuntimeError(f'Stage failed; preserve artifacts and inspect {log}')
        completed.append(list(arguments))
        print('Completed', ' '.join(arguments), flush=True)
    curve = {}
    for arm in ARMS:
        curve[arm] = {str(step): json.loads((locations(arm)[0] /
            f'test100_step{step:06d}/summary.json').read_text()) for step in STEPS}
    (ROOT / 'results.json').write_text(json.dumps(curve, indent=2))
    (ROOT / 'status.json').write_text(json.dumps(dict(status='complete', completed=completed), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('validate', 'all', 'train', 'evaluate'))
    parser.add_argument('arm', nargs='?', choices=ARMS)
    parser.add_argument('step', nargs='?', type=int, choices=STEPS)
    args = parser.parse_args()
    if args.stage == 'all':
        all_stages()
    elif args.stage == 'validate':
        validate()
    elif args.stage == 'train':
        train(args.arm)
    else:
        evaluate(args.arm, args.step)
