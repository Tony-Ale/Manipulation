"""Contracts for the single-agent learned-force and online grasp pipeline."""
from pathlib import Path
import ast
import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rl.ppo import LoggedPPO
from rl.force_policy import ForcePolicy
from rl.features import GeometryFeatures
from rl.grasp_learning import GraspLearner
from rl.callbacks import save_policy_bundle, TrainingCallback
from rl.training import load_agent
from rl.training import build_agent
from rl.config import load_config


class Task(gym.Env):
    observation_space = gym.spaces.Dict({
        'state': gym.spaces.Box(-np.inf,np.inf,(203,),np.float32),
        'geometry': gym.spaces.Box(-np.inf,np.inf,(128,3),np.float32)})
    action_space = gym.spaces.Box(-1.,1.,(14,),np.float32)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick=0
        return self.observation(), {'plan_available':True}
    def observation(self):
        state=np.zeros(203,np.float32)
        state[198]=self.tick>=1
        state[201]=self.tick>=2
        state[102]=self.tick/4
        return dict(state=state,geometry=np.zeros((128,3),np.float32))
    def step(self, action):
        self.tick+=1
        done=self.tick==4
        return self.observation(), float(-np.square(action).sum()), done, False, {
            'success':done,'plan_available':True,'completed':done,
            'status':'complete' if done else 'running'}


def policy(**overrides):
    torch.set_num_threads(1)
    env=VecNormalize(DummyVecEnv([Task]),norm_obs=False,norm_reward=False)
    model=LoggedPPO(ForcePolicy,env,n_steps=8,batch_size=4,n_epochs=1,use_sde=True,
        sde_sample_freq=2,seed=42,policy_kwargs=dict(
            native_fingers=dict(lower=[-1.]*7,upper=[1.]*7,gain=[500.]*7,friction=[.3]*7),
            release_progress=.8,mean_scale=[.01]*14,variance_epsilon=1e-12,separate_task_features=True,
            net_arch=dict(pi=[8],vf=[8]),features_extractor_class=GeometryFeatures,
            features_extractor_kwargs=dict(point_layers=[8]),optimizer_kwargs={}, **overrides))
    return model,env


@pytest.mark.parametrize('placement', [False, True])
def test_force_sampling_likelihood_gradients_and_paired_reload(tmp_path, placement):
    model,env=policy()
    config=dict(model=dict(point_layers=[8],hidden=16,proposals=1,predict_placement=placement),
                learning_rate=.001,batch_size=2,buffer_capacity=8,baseline_successes=2,baseline_max_episodes=4,pretrain_epochs=2,online_epochs=2,online_every_episodes=1,resume=None)
    model.grasp_learner=GraspLearner(config,42)
    try:
        obs=env.reset()
        for started,ready,progress in [(0,0,0),(1,0,.5),(1,1,.5),(1,1,.9)]:
            obs['state'][:,198]=started;obs['state'][:,201]=ready;obs['state'][:,102]=progress
            tensor,_=model.policy.obs_to_tensor(obs)
            action,value,logprob=model.policy(tensor)
            _,again,entropy=model.policy.evaluate_actions(tensor,action)
            torch.testing.assert_close(logprob,again)
            assert all(torch.isfinite(x).all() for x in (action,value,entropy))
        before={k:v.clone() for k,v in model.policy.state_dict().items()}
        model.learn(8)
        assert model.optimization_stats['actual']==2
        assert any(not torch.equal(before[k],v) for k,v in model.policy.state_dict().items())
        path=tmp_path/'checkpoint'
        save_policy_bundle(model,env,path,'final')
        predicted=model.predict(obs,deterministic=True)[0]
        torch.set_num_threads(2)
        restored,normalizer=load_agent(path,Task)
        try:
            assert torch.get_num_threads()==1
            np.testing.assert_array_equal(predicted,restored.predict(obs,deterministic=True)[0])
            for k,v in model.grasp_learner.network.state_dict().items():
                torch.testing.assert_close(v,restored.grasp_generator.state_dict()[k])
        finally:
            normalizer.close()
        (path/'grasp_generator.pt').unlink()
        with pytest.raises(FileNotFoundError):
            load_agent(path,Task)
    finally:
        env.close()


def test_production_has_no_experiment_imports():
    for folder in ('controller','rl','environment'):
        for path in Path(folder).rglob('*.py'):
            tree=ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):
                    assert not (node.module or '').startswith('outputs.'),path
                if isinstance(node,ast.Import):
                    assert not any(n.name.startswith('outputs.') for n in node.names),path


@pytest.mark.parametrize('change', ['normalized_state', 'missing_geometry'])
def test_force_interface_rejects_inputs_that_change_physical_phase_units(change):
    config=load_config()
    if change == 'normalized_state':
        config['normalization']['observations']=True
    else:
        config['observations']['object_geometry']=False
    with pytest.raises(ValueError,match='requires raw state and geometry'):
        build_agent(Task,config)


@pytest.mark.parametrize('placement', [False, True])
def test_completed_successes_update_generator_across_rollouts(tmp_path, placement):
    class Labels(Task):
        episode = 0
        def reset(self, **kwargs):
            self.episode += 1
            return super().reset(**kwargs)
        def step(self, action):
            obs,reward,done,truncated,info = super().step(action)
            info['success'] = done and self.episode % 2 == 1
            if done:
                # Deliberately supply labels on failures as well: the callback
                # must filter by actual terminal success, not presence of data.
                info['grasp_example'] = (np.zeros((128,6),np.float32),
                    np.zeros(24,np.float32),np.full(39 if placement else 30,.1,np.float32))
            return obs,reward,done,truncated,info
    model,old_env=policy()
    old_env.close()
    env=VecNormalize(DummyVecEnv([Labels]),norm_obs=False,norm_reward=False)
    model.set_env(env)
    learner=GraspLearner(dict(model=dict(point_layers=[8],hidden=16,proposals=1,predict_placement=placement),
        learning_rate=.001,batch_size=2,buffer_capacity=8,baseline_successes=2,baseline_max_episodes=4,pretrain_epochs=2,online_epochs=2,online_every_episodes=1,resume=None),42)
    model.grasp_learner=learner
    config=load_config()
    config['validation'].update(episodes=1,every_steps=1000)
    config['checkpoint_every_steps']=1000
    callback=TrainingCallback(lambda case:None,[{'seed':1}],config,tmp_path)
    try:
        model.learn(16,callback=callback)
        assert learner.samples == 2 and learner.updates == 4
        assert len(learner.buffer) == 2
        assert all('grasp_example' not in info for info in model.ep_info_buffer)
    finally:
        env.close()


def test_native_pad_vectors_point_towards_surface_and_use_object_frame():
    import mujoco
    from environment.config import load_yaml
    from environment.scene import Scene
    from controller.grasp import native_hand_targets
    from controller.finger_pads import FingerPads
    from rl.grasp import measure_grasp
    scene=Scene(load_yaml('configs/environment.yaml'))
    opening,closing=native_hand_targets(scene)
    feedback=measure_grasp(scene,dict(opening=opening,closing=closing),.001,scene.observe())
    pads=FingerPads(scene,opening,closing)
    obj=scene.pose('carton')
    for finger in range(3):
        point,normal=pads.world(scene.data,finger)
        witnesses=[]
        for geom in sorted(scene.object_geoms):
            segment=np.empty(6)
            distance=mujoco.mj_geomDistance(scene.model,scene.data,pads.pads[finger]['geom'],geom,np.inf,segment)
            witnesses.append((distance,segment[3:].copy()))
        surface=min(witnesses,key=lambda row:row[0])[1]
        # Transform back to world space: the vector must end on the measured
        # object surface, rather than point away from it.
        reconstructed=point+obj[:3,:3] @ feedback['geometry_error'][finger,:3]
        np.testing.assert_allclose(reconstructed,surface,atol=1e-12)


def test_attached_mesh_containment_jacobian_matches_native_fk():
    import mink
    import mujoco
    from environment.config import load_yaml
    from environment.scene import Scene
    from controller.placement import ContainedObject
    scene=Scene(load_yaml('configs/environment.yaml'))
    initial=scene.data.qpos.copy()
    transform=np.linalg.inv(scene.pose('carton')) @ scene.pose('grasp')
    limit=ContainedObject(scene,transform,.001)
    configuration=mink.Configuration(scene.model,q=initial)
    position,jacobian=limit.points_and_jacobian(configuration)
    for dof in scene.joint_v[:7]:
        velocity=np.zeros(scene.model.nv);velocity[dof]=1.
        plus=initial.copy();minus=initial.copy()
        mujoco.mj_integratePos(scene.model,plus,velocity,1e-6)
        mujoco.mj_integratePos(scene.model,minus,velocity,-1e-6)
        configuration.update(plus);upper,_=limit.points_and_jacobian(configuration)
        configuration.update(minus);lower,_=limit.points_and_jacobian(configuration)
        np.testing.assert_allclose((upper-lower)/2e-6,jacobian[:,dof],atol=1e-7,rtol=1e-6)
    np.testing.assert_array_equal(scene.data.qpos,initial)


def test_fresh_training_uses_selected_calibration_without_loading_learned_weights(monkeypatch):
    import json
    from environment.config import ROOT,load_yaml
    from rl.env import ResidualEnv
    noise_states=[]
    original_reset=ForcePolicy.reset_noise
    def reset(policy,*args,**kwargs):
        noise_states.append(policy.log_std.detach().clone())
        return original_reset(policy,*args,**kwargs)
    monkeypatch.setattr(ForcePolicy,'reset_noise',reset)
    config=load_config()
    e=load_yaml('configs/environment.yaml');e['viewer']['mode']='off' 
    c=load_yaml('configs/controller.yaml')
    model,env=build_agent(lambda:ResidualEnv(e,c,config),config)
    try:
        profile=json.loads((ROOT/'assets/models/learned_force_grasp/calibration.json').read_text())
        assert model.num_timesteps==0 and not model.policy.optimizer.state
        assert model.sde_sample_freq==profile['sde_sample_freq']==-1
        for field in ('force_noise_gain','force_mean_gain','release_gain'):
            np.testing.assert_allclose(getattr(model.policy,field).detach().cpu(),profile[field])
        np.testing.assert_allclose(model.policy.action_net.scale.cpu(),profile['mean_scale'])
        assert model.policy.action_dist.epsilon==profile['variance_epsilon']
        assert torch.count_nonzero(model.policy.action_net.weight)==0
        assert config['reward']['contact_loss_weight']==1.
        torch.testing.assert_close(noise_states[-1],model.policy.log_std)
    finally:env.close()


@pytest.mark.parametrize('neural',[False,True])
def test_analytical_approach_recovery_never_becomes_neural_search_fallback(monkeypatch,neural):
    from types import SimpleNamespace
    from environment.scene import Scene
    from environment.config import load_yaml
    import controller.pipeline as pipeline
    scene=Scene(load_yaml('configs/environment.yaml'))
    config=load_yaml('configs/controller.yaml')
    calls=[]
    def proposal(number,alternatives=()):
        return dict(number=number,alternatives=list(alternatives),diagnostics=[])
    def planner(*args,search):
        calls.append(search)
        return proposal(1,[proposal(2)]) if len(calls)==1 else proposal(3)
    def motion(scene,config,objects,grasp):
        if grasp['number']<3:raise ValueError('test blocked approach')
        return objects,None,np.eye(4),np.eye(4)
    monkeypatch.setattr(pipeline,'plan_grasp',planner)
    monkeypatch.setattr(pipeline,'grasp_motion',motion)
    monkeypatch.setattr(pipeline,'Plan',lambda *args:SimpleNamespace(grasp=args[4]))
    if neural:
        with pytest.raises(ValueError,match='No sampled grasp'):
            pipeline.prepare_controller(scene,config,grasp_generator=lambda *args:proposal(1,[proposal(2)]))
        assert not calls
    else:
        result=pipeline.prepare_controller(scene,config)
        assert result.grasp['number']==3 and len(calls)==2 and calls[0] is calls[1]


def test_final_evaluation_uses_post_optimizer_policy_and_generator(tmp_path,monkeypatch):
    from rl.training import train
    model,env=policy()
    learner=GraspLearner(dict(model=dict(point_layers=[8],hidden=16,proposals=1),
        learning_rate=.001,batch_size=2,buffer_capacity=8,baseline_successes=2,baseline_max_episodes=4,pretrain_epochs=2,online_epochs=2,online_every_episodes=1,resume=None),42)
    example=(np.zeros((128,6),np.float32),np.zeros(24,np.float32),np.ones(30,np.float32))
    learner.complete(example,True);learner.complete(example,True)
    learner.phase='ready'
    events=[]
    monkeypatch.setattr('rl.training.build_agent',lambda *args:(model,env))
    def evaluate(callback, **kwargs):
        assert kwargs['checkpoint'].name == 'final_step_000000008'
        events.append((callback.num_timesteps,callback.model._n_updates,learner.updates))
    monkeypatch.setattr(TrainingCallback,'_evaluate',evaluate)
    config=load_config();config['total_timesteps']=8;config['force_learning']=None
    config['logging']['tensorboard']=False
    config['validation'].update(every_steps=8,episodes=1)
    config['checkpoint_every_steps']=1000
    train(Task,config,tmp_path/'run',make_eval_env=lambda case:Task(),
          evaluation_cases=[{'seed':1}],grasp_learner=learner)
    assert events==[(8,1,2)]
    assert (tmp_path/'run/checkpoints/final_step_000000008/grasp_generator.pt').exists()

