"""Bounded orchestration tests: fake episodes, no physical training jobs."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from rl.grasp_learning import GraspLearner
from rl.training import prepare_generator
from test_online_grasp_learning import settings, example


class Baseline:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.seeds = []
        self.closed = False
    def reset(self, *, seed):
        self.seeds.append(seed)
        return None, {}
    def step(self, action):
        np.testing.assert_array_equal(action, np.zeros(14))
        success, label = next(self.outcomes)
        return None, 0., True, False, dict(success=success, grasp_example=label)
    def close(self):
        self.closed = True


def test_baseline_then_pretrain_and_ready_resume_skips_collection(tmp_path):
    torch.set_num_threads(1)
    learner = GraspLearner(settings(), 42)
    env = Baseline([(False, example(9)), (True, None), (True, example(.1)), (True, example(.2))])
    prepare_generator(learner, lambda:env, tmp_path, 42)
    assert env.closed and len(set(env.seeds)) == 4
    assert learner.phase == 'ready' and learner.baseline_attempts == 4
    assert learner.baseline_successes == learner.samples == 2
    assert learner.pretrain_epochs == 2 and learner.updates == 2
    restored = GraspLearner(settings(), 42)
    restored.load(tmp_path/'bootstrap/grasp_generator.pt')
    prepare_generator(restored, lambda:pytest.fail('Repeated baseline collection'), tmp_path/'new', 42)
    assert restored.updates == learner.updates and len(restored.buffer) == 2


def test_interrupted_collection_preserves_examples_and_seed_sequence(tmp_path):
    learner = GraspLearner(settings(), 42)
    first = Baseline([(True, example(.1))])
    with pytest.raises(StopIteration):
        prepare_generator(learner, lambda:first, tmp_path, 42)
    assert first.closed
    restored = GraspLearner(settings(), 42)
    restored.load(tmp_path/'bootstrap/grasp_generator.pt')
    second = Baseline([(True, example(.2))])
    prepare_generator(restored, lambda:second, tmp_path/'resume', 42)
    assert second.seeds[0] == first.seeds[1]
    assert restored.samples == restored.baseline_successes == 2
    assert restored.baseline_attempts == 2


def test_collection_limit_blocks_ppo_without_fake_labels(tmp_path):
    learner = GraspLearner(settings(), 42)
    env = Baseline([(False, example())]*4)
    with pytest.raises(RuntimeError, match='episode limit'):
        prepare_generator(learner, lambda:env, tmp_path, 42)
    assert env.closed and learner.phase == 'collection' and learner.updates == 0
    assert (tmp_path/'bootstrap/grasp_generator.pt').exists()


def test_pretraining_resume_continues_epochs_without_discarding_replay(tmp_path):
    learner = GraspLearner(settings(), 42)
    learner.complete(example(.1), True); learner.complete(example(.2), True)
    learner.phase = 'pretraining'
    learner.update(1)
    learner.save(tmp_path/'partial.pt')
    restored = GraspLearner(settings(), 42); restored.load(tmp_path/'partial.pt')
    prepare_generator(restored, None, tmp_path, 42)
    assert restored.pretrain_epochs == restored.updates == 2
    assert len(restored.buffer) == 2 and restored.phase == 'ready'


def test_generator_updates_after_ppo_optimizer_not_rollout_end():
    from test_production_integration import policy
    learner = GraspLearner(settings(), 42)
    learner.complete(example(.1), True)
    model, env = policy()
    model.grasp_learner = learner
    learner.pending_episodes = 1
    events = []
    policy_hook = model.policy.optimizer.register_step_post_hook(lambda *args:events.append('ppo'))
    generator_hook = learner.optimizer.register_step_post_hook(lambda *args:events.append('generator'))
    try:
        model.learn(8)
        assert events == ['ppo', 'ppo', 'generator', 'generator', 'generator']
        assert learner.online_blocks == 1
    finally:
        policy_hook.remove(); generator_hook.remove(); env.close()


def test_full_pair_resume_keeps_buffer_optimizers_and_total_target(tmp_path, monkeypatch):
    from test_production_integration import policy, Task
    from rl.config import load_config
    from rl.training import train
    model, env = policy()
    config = load_config()
    config['grasp_generator'] = settings()
    config['total_timesteps'] = 8
    config['force_learning'] = None  # This test resumes a supplied actor; force fitting is tested separately.
    config['logging']['tensorboard'] = False
    config['checkpoint_every_steps'] = 1000
    config['validation'].update(every_steps=1000, episodes=1)
    learner = GraspLearner(config['grasp_generator'], 42)
    learner.complete(example(.1), True); learner.complete(example(.2), True)
    learner.phase = 'ready'
    monkeypatch.setattr('rl.training.build_agent', lambda *args:(model, env))
    train(Task, config, tmp_path/'first', make_eval_env=lambda case:Task(),
          evaluation_cases=[{'seed':1}], grasp_learner=learner)
    first = tmp_path/'first/checkpoints/final_step_000000008'
    saved = torch.load(first/'grasp_generator.pt', weights_only=True)
    assert saved['phase'] == 'ppo' and saved['updates'] == 3
    config['grasp_generator']['resume'] = str(first)
    config['total_timesteps'] = 16
    resumed = GraspLearner(config['grasp_generator'], 42)
    monkeypatch.setattr('rl.training.build_agent', lambda *args:pytest.fail('Reinitialized PPO'))
    train(Task, config, tmp_path/'second', make_eval_env=lambda case:Task(),
          evaluation_cases=[{'seed':1}], grasp_learner=resumed)
    final = tmp_path/'second/checkpoints/final_step_000000016'
    assert final.exists() and resumed.samples == 2 and len(resumed.buffer) == 2
    assert resumed.updates == 3 and resumed.online_blocks == 1  # Unchanged replay is skipped.
    saved_policy = torch.load(final/'grasp_generator.pt', weights_only=True)
    assert saved_policy['optimizer']['state']


def test_cli_wires_analytical_training_and_neural_only_validation(monkeypatch):
    from pathlib import Path
    import rl.training as training
    import rl.env as environment_module
    from rl.config import load_config
    config = load_config(); config['grasp_generator'] = settings()
    created = []
    monkeypatch.setattr('sys.argv', ['rl.training'])
    monkeypatch.setattr(training, 'load_config', lambda *args:config)
    monkeypatch.setattr(training, 'validate_sampling_domain', lambda *args:None)
    monkeypatch.setattr(training, 'prepare_validation_cases', lambda *args:[{'seed':1}])
    monkeypatch.setattr(training, 'training_provenance', lambda *args:{})
    monkeypatch.setattr(environment_module, 'ResidualEnv', lambda *args, **kw:created.append(kw))
    def run(make_env, config, **kwargs):
        assert kwargs['grasp_learner'].samples == 0
        assert 'make_baseline_env' not in kwargs and 'make_teacher_env' not in kwargs
        make_env(); kwargs['make_collection_env'](); kwargs['make_eval_env']({'seed':1})
        return Path('not-launched')
    monkeypatch.setattr(training, 'train', run)
    training.main()
    assert created[0] == dict(collect_grasps=True, grasp_network=None, grasp_fallback=False)
    assert created[1] == dict(collect_grasps=True, learned_force=False)
    assert created[2]['grasp_network'] is not None
    assert 'grasp_fallback' not in created[2]


def test_exhausted_collection_can_resume_with_extended_episode_limit(tmp_path):
    learner = GraspLearner(settings(), 42)
    learner.baseline_attempts = 4
    learner.complete(example(.1), True); learner.baseline_successes = 1
    learner.save(tmp_path/'limited.pt')
    config = settings(); config['baseline_max_episodes'] = 5
    restored = GraspLearner(config, 42); restored.load(tmp_path/'limited.pt')
    env = Baseline([(True, example(.2))])
    prepare_generator(restored, lambda:env, tmp_path, 42)
    assert restored.phase == 'ready' and restored.baseline_attempts == 5


def test_paired_checkpoint_restores_global_and_scene_rng_streams(tmp_path):
    import random
    from test_production_integration import policy, Task
    from rl.callbacks import save_policy_bundle
    from rl.training import load_agent, restore_training_state
    model, env = policy()
    model.grasp_learner = GraspLearner(settings(), 42)
    try:
        env.reset()
        path = tmp_path/'pair'
        save_policy_bundle(model, env, path, 'test')
        expected = (torch.rand(3), np.random.random(3), random.random(),
                    env.venv.envs[0].unwrapped.np_random.integers(2**32))
        restored, vector = load_agent(path, Task)
        try:
            restore_training_state(path, vector)
            torch.testing.assert_close(torch.rand(3), expected[0], rtol=0, atol=0)
            np.testing.assert_array_equal(np.random.random(3), expected[1])
            assert random.random() == expected[2]
            assert vector.venv.envs[0].unwrapped.np_random.integers(2**32) == expected[3]
        finally:
            vector.close()
    finally:
        env.close()


def test_final_best_uses_final_bundle_even_with_same_step_periodic_bundle(tmp_path,monkeypatch):
    import json
    from test_production_integration import policy,Task
    from rl.callbacks import TrainingCallback,save_policy_bundle
    from rl.config import load_config
    from stable_baselines3.common.logger import configure
    model,env=policy();logger=configure(str(tmp_path),[]);model.set_logger(logger)
    model.grasp_learner=GraspLearner(settings(),42)
    config=load_config();config['validation']['episodes']=1
    callback=TrainingCallback(lambda case:Task(),[{'seed':1}],config,tmp_path)
    callback.init_callback(model);callback.num_timesteps=model.num_timesteps=8
    monkeypatch.setattr('rl.callbacks.rollout',lambda *args:dict(success=True,completed=True,plan_available=True))
    try:
        periodic=callback._save_checkpoint()
        with torch.no_grad():model.policy.action_net.bias.add_(.1)
        final=tmp_path/'checkpoints/final_step_000000008'
        save_policy_bundle(model,env,final,'final')
        callback._evaluate(checkpoint=final)
        best=json.loads((tmp_path/'best.json').read_text())
        assert best['path']=='checkpoints/final_step_000000008'
        assert periodic.exists()
    finally:env.close();logger.close()
