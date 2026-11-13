"""Production promotion contracts; tiny synthetic updates, no training job."""
from copy import deepcopy
import json
import random

import numpy as np
import pytest
import torch

from rl.config import load_config
from rl.grasp_learning import GraspLearner
from test_production_integration import policy


def generator():
    torch.set_num_threads(1)
    config = deepcopy(load_config()['grasp_generator'])
    config.update(pretrain_epochs=6, buffer_capacity=32, baseline_successes=16, refresh_step=12,
                  early_stopping=dict(check_every=2, patience=2))
    config['model'].update(point_layers=[8], hidden=16)
    learner = GraspLearner(config, 42)
    rng = np.random.default_rng(7)
    for family in ('bottle', 'carton', 'mug', 'triangular_prism'):
        for seed in range(4):
            sample = (rng.normal(size=(2, 8, 6)).astype('float32'),
                      rng.normal(size=24).astype('float32'), rng.normal(size=39).astype('float32'))
            learner.complete(sample, True, record=dict(seed=100*len(learner.buffer)+seed, family=family, source='baseline'))
    learner.baseline_successes = 16
    return learner


def test_fresh_generator_fit_matches_qualified_experiment(tmp_path):
    from outputs.earlystop_refresh100k_20261106.run import fit_generator
    current, reference = generator(), generator()
    current.fit()
    fit_generator(reference, reference.records, tmp_path, check_every=2, patience_checks=2, max_epochs=6)
    for key, value in current.network.state_dict().items():
        torch.testing.assert_close(value, reference.network.state_dict()[key], rtol=0, atol=0)
    assert current.epochs == reference.epochs
    assert current.rng.bit_generator.state == reference.rng.bit_generator.state
    assert len(current.buffer) == 16
    train, hold = current.fit_state['train'], current.fit_state['holdout']
    assert not set(train).intersection(hold)
    assert len(hold) == 4
    expected = np.stack([current.buffer[i][2] for i in train]).mean(0)
    np.testing.assert_allclose(current.network.mean, expected, atol=1e-6)


def test_early_stopping_resumes_split_best_weights_and_optimizer(tmp_path):
    complete, interrupted = generator(), generator()
    complete.fit()
    path = tmp_path/'partial.pt'
    def stop():
        interrupted.save(path)
        raise InterruptedError('test interruption after completed check')
    with pytest.raises(InterruptedError):
        interrupted.fit(checkpoint=stop)
    restored = generator()
    restored.load(path)
    restored.fit()
    assert restored.fit_state['history'] == complete.fit_state['history']
    assert restored.fit_state['best_epoch'] == complete.fit_state['best_epoch']
    for key, value in complete.network.state_dict().items():
        torch.testing.assert_close(restored.network.state_dict()[key], value, rtol=0, atol=0)
    assert restored.rng.bit_generator.state == complete.rng.bit_generator.state
    for key, value in complete.optimizer.state_dict()['state'].items():
        for name, tensor in value.items():
            torch.testing.assert_close(restored.optimizer.state_dict()['state'][key][name], tensor, rtol=0, atol=0)


def test_early_stopping_restores_best_instead_of_last(monkeypatch):
    learner = generator()
    losses = iter([.2, .3, .4])
    monkeypatch.setattr(learner, 'holdout_loss', lambda: next(losses))
    best = {}
    def checked():
        if learner.epochs == 2:
            best.update({k: v.clone() for k, v in learner.network.state_dict().items()})
    assert learner.fit(checkpoint=checked) == .2
    assert learner.epochs == 2 and learner.fit_state['stopped_epoch'] == 6
    for key, value in best.items():
        torch.testing.assert_close(learner.network.state_dict()[key], value, rtol=0, atol=0)


def test_baseline_collection_balances_active_families_and_records_scenes(tmp_path, monkeypatch):
    from rl.training import prepare_generator
    from test_grasp_pipeline import Baseline
    from test_online_grasp_learning import settings, example
    learner = GraspLearner(settings(), 42)
    learner.config.update(baseline_successes=4, baseline_max_episodes=4)
    domains = []
    def sample(domain, seed):
        domains.append(list(domain['objects']['types']))
        return dict(seed=seed, object_type=domain['objects']['types'][0])
    monkeypatch.setattr('environment.cases.sample_case', sample)
    class Balanced(Baseline):
        environment_config = dict(objects=dict(types=['a', 'b']))
        def step(self, action):
            result = super().step(action)
            result[-1]['case'] = self.fixed_case
            return result
    env = Balanced([(True, example(.1))]*4)
    prepare_generator(learner, lambda: env, tmp_path, 42)
    assert [r['family'] for r in learner.records] == ['a', 'a', 'b', 'b']
    assert domains == [['a', 'b'], ['a', 'b'], ['b'], ['b']]
    restored = GraspLearner(learner.config, 42)
    restored.load(tmp_path/'bootstrap/grasp_generator.pt')
    assert restored.records == learner.records


def test_refresh_once_preserves_policy_rng_live_network_and_paired_checkpoints(tmp_path):
    learner = generator()
    learner.phase = 'ppo'
    model, env = policy(learn_acquisition=True)
    from stable_baselines3.common.logger import configure
    model.set_logger(configure(None, []))
    model.grasp_learner = learner
    model.run_output = tmp_path
    network = learner.network
    before = {key: value.clone() for key, value in model.policy.state_dict().items()}
    try:
        model.num_timesteps = 8
        model.update_grasp_generator()
        assert learner.online_blocks == 0
        model.num_timesteps = 16
        rng = torch.get_rng_state().clone()
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        model.update_grasp_generator()
        assert learner.online_blocks == 1 and learner.refreshed
        assert network is learner.network
        assert random.getstate() == python_rng
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
        assert all(torch.equal(value, model.policy.state_dict()[key]) for key, value in before.items())
        for name, refreshed in [('before_generator_refresh', False), ('after_generator_refresh', True)]:
            folder = tmp_path/'checkpoints'/name
            assert json.loads((folder/'manifest.json').read_text())['status'] == 'complete'
            state = torch.load(folder/'grasp_generator.pt', weights_only=True)
            assert state['refreshed'] is refreshed and len(state['records']) == 16
        restored = generator()
        restored.load(tmp_path/'checkpoints/after_generator_refresh/grasp_generator.pt')
        restored.training_step = 32
        assert restored.online_update() is None
        assert restored.online_update(final=True) is None
    finally:
        env.close()


def test_force_stage_updates_features_and_acquisition_then_protects_features():
    model, env = policy(learn_acquisition=True)
    p = model.policy
    try:
        p.set_learning_stage('force')
        assert all(v.requires_grad for v in p.force_net.parameters())
        assert p.position_head.weight.requires_grad
        assert not p.arm_delta.weight.requires_grad
        p.set_learning_stage('task')
        assert not any(v.requires_grad for v in p.force_net.parameters())
        assert p.action_net.weight.requires_grad and p.position_head.weight.requires_grad
        obs = env.reset()
        obs['state'][:, 198] = 1.
        obs['state'][:, 102] = .5
        tensor, _ = p.obs_to_tensor(obs)
        p.optimizer.zero_grad()
        p.get_distribution(tensor).distribution.mean.sum().backward()
        assert p.action_net.weight.grad[7:].abs().sum() > 0
        assert p.action_net.weight.grad[:7].count_nonzero() == 0
        assert all(v.grad is None for v in p.force_net.parameters())
    finally:
        env.close()


def test_production_defaults_match_selected_recipe():
    config = load_config()
    assert config['ppo']['learning_rate'] == 1e-4 and config['ppo']['n_epochs'] == 2
    assert config['force_learning']['steps'] == 12288
    assert config['force_learning']['learning_rate'] == 3e-4
    g = config['grasp_generator']
    assert g['model']['predict_placement'] and g['model']['proposals'] == 4
    assert g['refresh_step'] == 50000 and g['baseline_successes'] == 128


def test_append_only_replay_growth_and_metadata_resume(tmp_path):
    learner = generator()
    learner.config['buffer_capacity'] = 16
    learner.phase = 'ppo'
    learner.complete(learner.buffer[0], True, record=dict(seed=9999, family='mug', source='ppo'))
    assert learner.config['buffer_capacity'] == 32 and len(learner.buffer) == 17
    path = tmp_path/'grown.pt'
    learner.save(path)
    restored = generator()
    restored.config['buffer_capacity'] = 16
    restored.load(path)
    assert len(restored.buffer) == 17 and restored.config['buffer_capacity'] == 32
    assert restored.records == learner.records


def test_bootstrap_stages_refresh_and_final_save_work_together(tmp_path, monkeypatch):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from rl.training import train
    from rl.callbacks import TrainingCallback
    from test_production_integration import Task
    learner = generator()
    source = tmp_path/'source'
    source.mkdir()
    learner.phase = 'pretraining'
    learner.save(source/'grasp_generator.pt')
    sample = dict(state=torch.linspace(-.1, .1, 203), geometry=torch.zeros(128, 3),
                  action=torch.full((7,), .02), negative=torch.ones(7), positive=torch.ones(7))
    torch.save([dict(seed=i, family='object', success=True, samples=[sample]) for i in range(4)],
               source/'force_teacher.pt')
    label = deepcopy(learner.buffer[0])
    class Labels(Task):
        episodes = 0
        def reset(self, **kwargs):
            self.episodes += 1
            return super().reset(**kwargs)
        def step(self, action):
            result = super().step(action)
            if result[2]:
                result[-1].update(grasp_example=label, case=dict(seed=10000+self.episodes, object_type='mug'))
            return result
    model, old = policy(learn_acquisition=True)
    vector = VecNormalize(DummyVecEnv([Labels]), norm_obs=False, norm_reward=False)
    model.set_env(vector)
    old.close()
    config = load_config()
    config['grasp_generator'] = deepcopy(learner.config)
    config['grasp_generator']['resume'] = str(source/'grasp_generator.pt')
    config.update(total_timesteps=24, checkpoint_every_steps=8)
    config['force_learning'] = dict(pretrain_epochs=2, patience=1, steps=8, learn_acquisition=True)
    config['logging']['tensorboard'] = False
    config['validation'].update(every_steps=24, episodes=1)
    config['ppo'].update(n_steps=8, batch_size=4, n_epochs=1)
    evaluations = []
    def evaluate(callback, **kwargs):
        evaluations.append(callback.num_timesteps)
        callback.last_eval_step = callback.num_timesteps
    monkeypatch.setattr('rl.training.build_agent', lambda *args: (model, vector))
    monkeypatch.setattr(TrainingCallback, '_evaluate', evaluate)
    output = train(Labels, config, tmp_path/'run', grasp_learner=learner,
                   make_eval_env=lambda case: Labels(), evaluation_cases=[{'seed': 1}])
    assert model.num_timesteps == 24 and model.policy.learning_stage == 'task'
    assert learner.online_blocks == 1 and learner.refreshed
    assert len(learner.buffer) == len(learner.records) == 22
    assert evaluations == [24]
    final = output/'checkpoints/final_step_000000024'
    saved = torch.load(final/'grasp_generator.pt', weights_only=True)
    assert saved['refreshed'] and saved['online_blocks'] == 1 and len(saved['buffer']) == 22
    assert (output/'checkpoints/before_generator_refresh/policy.zip').exists()
    assert (output/'checkpoints/after_generator_refresh/policy.zip').exists()
