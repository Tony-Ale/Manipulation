"""Episode-triggered generator updates; synthetic data only, no physical training."""
import numpy as np
from rl.grasp_learning import GraspLearner
from test_online_grasp_learning import settings, example


def make_learner():
    config=settings();config['online_every_episodes']=20;config['online_epochs']=3
    model=GraspLearner(config,42)
    model.complete(example(.1),True)
    model.trained_revision=model.replay_revision
    model.phase='ppo'
    return model


def test_twenty_episode_threshold_counts_failures_and_carries_excess():
    model=make_learner()
    for _ in range(19):model.episode_completed(None,False)
    model.complete(example(.2),True)
    assert model.online_update() is None and model.updates==0
    for _ in range(4):model.episode_completed(None,False)
    assert np.isfinite(model.online_update())
    assert model.pending_episodes==3 and model.online_blocks==1
    assert model.epochs==3
    assert model.online_update() is None


def test_no_new_data_skips_interval_without_delaying_next_interval():
    model=make_learner()
    for _ in range(21):model.episode_completed(None,False)
    assert model.online_update() is None
    assert model.pending_episodes==1 and model.updates==0
    model.episode_completed(example(.2),True)
    assert model.online_update() is None
    assert np.isfinite(model.online_update(final=True))
    assert model.pending_episodes==0 and model.online_blocks==1
    assert model.online_update(final=True) is None


def test_many_short_episodes_coalesce_to_one_update_per_boundary():
    model=make_learner()
    for i in range(63):model.episode_completed(example(.2) if i==0 else None,i==0)
    model.online_update()
    assert model.pending_episodes==3 and model.online_blocks==1 and model.epochs==3


def test_schedule_and_dirty_replay_resume_exactly(tmp_path):
    model=make_learner()
    for i in range(19):model.episode_completed(example(.2) if i==0 else None,i==0)
    path=tmp_path/'generator.pt';model.save(path)
    restored=GraspLearner(model.config,42);restored.load(path)
    assert restored.pending_episodes==19
    for m in (model,restored):
        m.episode_completed(None,False);m.online_update()
    assert model.rng.bit_generator.state==restored.rng.bit_generator.state
    assert restored.online_blocks==1 and restored.trained_revision==model.trained_revision
    import torch
    for a,b in zip(model.network.parameters(),restored.network.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_pretraining_marks_baseline_as_already_learned():
    model=make_learner();model.trained_revision=0
    model.finish_pretraining()
    assert model.online_update(final=True) is None


def test_discarded_reservoir_example_does_not_create_dirty_replay():
    model=make_learner()
    for i in range(10):model.complete(example(i),True)
    model.trained_revision=model.replay_revision
    class Discard:
        def integers(self,n):return n-1
    model.rng=Discard()
    model.episode_completed(example(.5),True)
    assert model.samples>model.config['buffer_capacity']
    assert model.online_update(final=True) is None


def test_final_flush_precedes_paired_save_and_evaluation(tmp_path,monkeypatch):
    from test_production_integration import policy,Task
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    from rl.config import load_config
    import rl.training as training
    from rl.callbacks import TrainingCallback
    class Labels(Task):
        def step(self,action):
            obs,reward,done,truncated,info=super().step(action)
            if done:info['grasp_example']=example(.5)
            return obs,reward,done,truncated,info
    model,old=policy();vector=VecNormalize(DummyVecEnv([Labels]),norm_obs=False,norm_reward=False)
    model.set_env(vector);old.close()
    learner=make_learner();learner.phase='ready'
    config=load_config();config['grasp_generator']=learner.config;config['force_learning']=None
    config['total_timesteps']=8;config['logging']['tensorboard']=False
    config['validation'].update(every_steps=1000,episodes=1);config['checkpoint_every_steps']=1000
    events=[];save=training.save_policy_bundle
    def saved(*args):
        events.append(('save',learner.updates));return save(*args)
    monkeypatch.setattr(training,'build_agent',lambda *args:(model,vector))
    monkeypatch.setattr(training,'save_policy_bundle',saved)
    monkeypatch.setattr(TrainingCallback,'_evaluate',lambda self,**kw:events.append(('evaluate',learner.updates)))
    training.train(Labels,config,tmp_path/'run',grasp_learner=learner,make_eval_env=lambda c:Labels(),
        make_teacher_env=lambda c:Labels(),evaluation_cases=[{'seed':1}])
    assert learner.online_blocks==1 and learner.pending_episodes==0
    # Three examples, two minibatches per epoch, three epochs: all after PPO.
    assert events==[('save',6),('evaluate',6)]
    restored=GraspLearner(learner.config,42)
    restored.load(tmp_path/'run/checkpoints/final_step_000000008/grasp_generator.pt')
    assert restored.online_update(final=True) is None
