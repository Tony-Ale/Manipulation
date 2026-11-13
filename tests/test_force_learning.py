"""Native teacher labels and preservation of the existing controller."""
from copy import deepcopy
import numpy as np
from environment.config import load_yaml
from environment.scene import Scene
from rl.actions import FingerEffortResidual


def test_teacher_inverse_reconstructs_effort_in_both_directions():
    scene = Scene(load_yaml('configs/environment.yaml'))
    adapter = FingerEffortResidual(scene)
    nominal = scene.data.ctrl.copy()
    for sign in (-1., 1.):
        desired = adapter.apply(nominal, np.r_[np.zeros(7), np.full(7, .3*sign)])
        inverse = adapter.inverse_effort(nominal, desired)
        reconstructed = adapter.apply(nominal, np.r_[np.zeros(7), inverse])
        np.testing.assert_allclose(adapter.effort(reconstructed), adapter.effort(desired), atol=1e-10)
    np.testing.assert_array_equal(adapter.inverse_effort(nominal, nominal), np.zeros(7))


def test_force_fit_uses_separate_scenes_and_preserves_background():
    import torch
    from test_production_integration import policy
    from rl.force_learning import fit_force
    model, env = policy()
    try:
        rng = np.random.default_rng(6)
        episodes = []
        for seed in range(8):
            samples = []
            for _ in range(8):
                state = rng.normal(0,.1,203).astype(np.float32)
                samples.append(dict(state=state, geometry=np.zeros((128,3),np.float32),
                                    action=np.full(7,.05,np.float32),
                                    negative=np.ones(7,np.float32),positive=np.ones(7,np.float32)))
            episodes.append(dict(seed=seed, family=str(seed%2), samples=samples))
        before = deepcopy(model.policy.features_extractor.state_dict())
        actor = deepcopy(model.policy.mlp_extractor.state_dict())
        report = fit_force(model,episodes,epochs=3,patience=2,batch_size=16)
        assert set(report['training_seeds']).isdisjoint(report['holdout_seeds'])
        assert len(report['holdout_seeds']) == 2
        assert not any(p.requires_grad for p in model.policy.force_net.parameters())
        with torch.no_grad():
            fit=[s for e in episodes if e['seed'] in report['training_seeds'] for s in e['samples']]
            observations={k:torch.as_tensor(np.stack([s[k] for s in fit])) for k in ('state','geometry')}
            features=model.policy.features_extractor(observations)
            latent=model.policy.mlp_extractor.forward_actor(features)
            std=(latent.square() @ model.policy.log_std.exp().square()+model.policy.action_dist.epsilon).sqrt()
            torch.testing.assert_close(std.median(dim=0).values,model.policy.action_net.scale,rtol=1e-5,atol=1e-8)
        for key,value in before.items():
            torch.testing.assert_close(model.policy.features_extractor.state_dict()[key],value,rtol=0,atol=0)
        for key,value in actor.items():
            torch.testing.assert_close(model.policy.mlp_extractor.state_dict()[key],value,rtol=0,atol=0)
    finally:
        env.close()


def test_task_stage_refines_grip_output_with_frozen_internal_features(tmp_path):
    import torch
    from test_production_integration import policy
    from stable_baselines3.common.logger import configure
    model, env = policy()
    try:
        p = model.policy
        p.set_learning_stage('task')
        model.policy_kwargs['learning_stage'] = 'task'
        obs = env.reset()
        obs['state'][:,198] = 1.
        obs['state'][:,201] = 0.
        obs['state'][:,102] = .5
        tensor,_ = p.obs_to_tensor(obs)
        before = p.get_distribution(tensor).distribution.mean.detach().clone()
        noise = p.get_distribution(tensor).distribution.stddev.detach().clone()
        state = deepcopy(p.force_net.state_dict())
        model.set_logger(configure(str(tmp_path/'log'), []))
        model.learn(8)
        after = p.get_distribution(tensor).distribution.mean.detach()
        assert not torch.equal(before[:,7:], after[:,7:])
        assert torch.isfinite(p.get_distribution(tensor).distribution.stddev).all()
        for key,value in state.items():
            torch.testing.assert_close(p.force_net.state_dict()[key], value, rtol=0, atol=0)
        path=tmp_path/'policy.zip';model.save(path)
        from rl.ppo import LoggedPPO
        restored=LoggedPPO.load(path,device='cpu')
        assert restored.policy.learning_stage == 'task'
        assert not any(p.requires_grad for p in restored.policy.force_net.parameters())
    finally:
        env.close()


def test_fresh_ppo_from_completed_generator_runs_both_stages(tmp_path, monkeypatch):
    import torch
    from test_production_integration import policy, Task
    from test_online_grasp_learning import learner, example
    from rl.config import load_config
    from rl.training import train
    model, env = policy()
    generator = learner()
    generator.complete(example(), True)
    generator.phase = 'ready'
    source = tmp_path/'source'
    source.mkdir()
    generator.save(source/'grasp_generator.pt')
    samples = [dict(state=np.linspace(-.1,.1,203,dtype=np.float32),geometry=np.zeros((128,3),np.float32),
                    action=np.full(7,.02,np.float32),negative=np.ones(7,np.float32),
                    positive=np.ones(7,np.float32)) for _ in range(4)]
    bank=[dict(seed=seed,family='object',success=True,samples=[{k:torch.from_numpy(v) for k,v in s.items()}
                                                for s in samples]) for seed in range(4)]
    torch.save(bank,source/'force_teacher.pt')
    config=load_config();config['grasp_generator']=generator.config.copy()
    config['grasp_generator']['resume']=str(source/'grasp_generator.pt')
    config['force_learning']=dict(pretrain_epochs=2,patience=1,steps=8)
    config.update(total_timesteps=16,checkpoint_every_steps=1000)
    config['validation'].update(every_steps=1000,episodes=1)
    config['logging']['tensorboard']=False
    monkeypatch.setattr('rl.training.build_agent',lambda *args:(model,env))
    output=train(Task,config,tmp_path/'run',grasp_learner=generator,
                 make_eval_env=lambda case:Task(),evaluation_cases=[{'seed':1}])
    assert (output/'bootstrap/force_pretraining.json').exists()
    assert model.num_timesteps == 16
    assert model.policy.learning_stage == 'task'
    assert (output/'checkpoints/final_step_000000016/grasp_generator.pt').exists()


def test_exploration_calibration_changes_noise_not_mean_or_value():
    import torch
    from test_production_integration import policy
    from rl.force_learning import calibrate_exploration
    model, env = policy()
    try:
        obs=env.reset();obs['state'][:,198]=1.;obs['state'][:,102]=.5
        tensor,_=model.policy.obs_to_tensor(obs)
        p=model.policy
        with torch.no_grad():
            mean=p.get_distribution(tensor).distribution.mean.clone()
            value=p.predict_values(tensor).clone()
            features=p.features_extractor(tensor)
        calibrate_exploration(p,features)
        with torch.no_grad():
            torch.testing.assert_close(p.get_distribution(tensor).distribution.mean,mean,rtol=0,atol=0)
            torch.testing.assert_close(p.predict_values(tensor),value,rtol=0,atol=0)
        p.reset_noise(1)
        action,_,logprob=p(tensor)
        _,again,_=p.evaluate_actions(tensor,action)
        torch.testing.assert_close(logprob,again)
    finally:
        env.close()


def test_force_ppo_refines_readout_and_internal_features(tmp_path):
    import torch
    from test_production_integration import policy
    from stable_baselines3.common.logger import configure
    model,env=policy()
    try:
        p=model.policy;p.set_learning_stage('force')
        model.policy_kwargs['learning_stage']='force'
        before=deepcopy(p.force_net.state_dict())
        head=p.action_net.weight.detach().clone()
        model.set_logger(configure(str(tmp_path/'log'),[]))
        model.learn(8)
        assert any(not torch.equal(p.force_net.state_dict()[key],value) for key,value in before.items())
        torch.testing.assert_close(p.action_net.weight[:7],head[:7],rtol=0,atol=0)
        assert not torch.equal(p.action_net.weight[7:],head[7:])
    finally:
        env.close()


def test_calibration_retains_requested_exploration_offset():
    import torch
    from test_production_integration import policy
    from rl.force_learning import calibrate_exploration
    model,env=policy()
    try:
        obs=env.reset();obs['state'][:,198]=1.;obs['state'][:,102]=.5
        tensor,_=model.policy.obs_to_tensor(obs)
        p=model.policy
        with torch.no_grad():features=p.features_extractor(tensor)
        calibrate_exploration(p,features)
        with torch.no_grad():
            reference=p.get_distribution(tensor).distribution.stddev.clone()
            command=p.get_distribution(tensor).distribution.mean.clone()
        calibrate_exploration(p,features,target_std=(2*p.action_net.scale).tolist())
        with torch.no_grad():
            torch.testing.assert_close(p.get_distribution(tensor).distribution.stddev,2*reference,
                                       rtol=1e-5,atol=1e-8)
            torch.testing.assert_close(p.get_distribution(tensor).distribution.mean,command,rtol=0,atol=0)
    finally:
        env.close()
