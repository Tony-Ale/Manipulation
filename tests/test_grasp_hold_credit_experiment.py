"""Contracts for the side objective; no controller or physical limits change."""
from types import SimpleNamespace
from unittest.mock import patch
import json
import numpy as np
import pytest
import torch
from outputs.protected_force_20261109.grasp_hold_credit import (
    GraspHoldEnv, disturbance, local_transition)
from outputs.protected_force_20261109.terminal_failure50k import TerminalEnv
from outputs.protected_force_20261109.acquisition_credit import AcquisitionTrace
from outputs.protected_force_20261109 import merged50k as shared


def environment():
    env = object.__new__(GraspHoldEnv)
    env.local_active, env.local_potential, env.local_return = True, .5, 0.
    env.local_outcome = None
    env.local_boundary_reason = None
    env.dt, env.horizon_steps = .01, 2200
    env.rl_config = {'ppo': {'gamma': .998}}
    env.environment_config = {'evaluation': {'linear_speed': .01, 'angular_speed': .1}}
    env.holding_failure = SimpleNamespace(release_started=False)
    env.quality = lambda:.8
    env.source_time, env.command_time = 8., 8.01
    env.controller = SimpleNamespace(plan=SimpleNamespace(demonstration=SimpleNamespace(
        times=np.array([0.,22.]), events={'grasp': {'start_seconds':4.}})))
    env.scene = SimpleNamespace(model=None, data=None, body_ids={'carton':0})
    return env


def step(env, *, ended=False, penalty=0., ticks=5, released=False):
    def physical(action):
        env.hold_ticks = ticks
        env.holding_failure.release_started = released
        return {}, 2.+penalty, ended, False, {'reward_terms': {'terminal_failure':penalty}}
    with patch.object(TerminalEnv,'step',side_effect=physical):
        return env.step(np.zeros(14))


def test_later_loss_reaches_local_return_once_and_preserves_task_reward():
    env = environment()
    _,reward,done,_,info = step(env)
    assert not done and not info['acquisition_credit']['boundary'] and reward==2.
    _,reward,done,_,info = step(env,ended=True,penalty=-10.,ticks=2)
    assert done and reward==-8.
    assert info['grasp_hold']['terms']['failure']==-10.
    assert info['acquisition_credit']['boundary']
    assert 'grasp_hold_return' in info and 'acquisition_score' not in info
    _,_,_,_,info = step(env,ended=True,penalty=-10.)
    assert info['acquisition_credit']['reward']==0.


def test_release_ends_local_credit_and_later_timeout_remains_task_only():
    env = environment()
    *_,info = step(env,released=True)
    assert info['acquisition_credit']['boundary']
    assert info['grasp_hold']['terms']['failure']==0.
    _,reward,_,_,info = step(env,ended=True,penalty=-10.,released=True)
    assert reward==-8. and info['acquisition_credit']['reward']==0.


def test_release_before_failure_in_same_action_does_not_charge_local_failure():
    env = environment()
    *_,info = step(env,ended=True,penalty=-10.,released=True,ticks=2)
    assert info['grasp_hold']['terms']['failure']==0.


def test_bad_contact_does_not_latch_future_quality_to_zero():
    env = environment()
    env.quality = lambda:0.
    step(env)
    env.quality = lambda:1.
    *_,info = step(env)
    assert info['grasp_hold']['terms']['quality'] > 0.
    assert info['grasp_hold']['terms']['shaping'] > 0.


@pytest.mark.parametrize('ticks',[1,2,5])
def test_dense_term_uses_actual_executed_interval(ticks):
    env = environment()
    *_,info = step(env,ticks=ticks)
    assert info['grasp_hold']['terms']['quality']==pytest.approx(.8*ticks*.01/22.)


def test_disturbance_is_bounded_and_stationary_object_costs_zero():
    criteria = {'linear_speed':.01,'angular_speed':.1}
    assert disturbance(0.,0.,criteria)==0.
    assert 0.<disturbance(.02,.2,criteria)<disturbance(100.,100.,criteria)<1.


def test_approach_cost_only_reads_object_velocity_before_closure():
    env = environment()
    env.local_active,env.approach_cost,env.hold_ticks = True,0.,0
    def velocity(model,data,kind,index,array,local):
        array[:] = [0.,0.,.1, .01,0.,0.]
    with (patch.object(TerminalEnv,'_advance',return_value=np.zeros(14)),
          patch('outputs.protected_force_20261109.grasp_hold_credit.mujoco.mj_objectVelocity',side_effect=velocity) as query):
        env.command_time = 3.99
        env._advance(np.zeros(14))
        assert env.approach_cost==pytest.approx((2/3)*.01/4.)
        cost = env.approach_cost
        for time in (4.,4.01,6.,10.):
            env.command_time = time
            env._advance(np.zeros(14))
        assert env.approach_cost==cost and query.call_count==1
        env.holding_failure.release_started=True
        ticks=env.hold_ticks
        env._advance(np.zeros(14))
        assert env.hold_ticks==ticks


def test_boundary_has_no_value_bootstrap():
    reward,terms = local_transition(.4,.9,elapsed=.02,horizon=22.,gamma=.998,
                                    boundary=True,approach_cost=0.,failure_penalty=-10.)
    assert terms['shaping']==-.4
    assert reward==pytest.approx(-10.4+.9*.02/22.)


def test_callback_records_holding_return_without_old_score_label(tmp_path):
    buffer=SimpleNamespace(pos=0,local_values=np.zeros((1,1)),local_rewards=np.zeros((1,1)),
        local_active=np.zeros((1,1),bool),local_boundary=np.zeros((1,1),bool))
    callback=AcquisitionTrace()
    callback.model=SimpleNamespace(rollout_buffer=buffer,device='cpu',_last_obs=np.zeros((1,1)),
        policy=SimpleNamespace(local_value=lambda obs:torch.tensor([.2])))
    callback.locals=dict(dones=[True],infos=[dict(case={'seed':1},success=False,
        terminal_failure_reason='object_lost',grasp_hold_return=-10.,
        grasp_hold={'boundary_reason':'object_lost'},
        acquisition_credit=dict(active=True,boundary=True,reward=-10.))])
    with patch.object(shared,'OUT',tmp_path):
        assert callback._on_step()
    record=json.loads((tmp_path/'acquisition_episodes.jsonl').read_text())
    assert record['grasp_hold_return']==-10. and record['local_boundary']=='object_lost'
    assert 'acquisition_score' not in record
    assert buffer.local_rewards[0,0]==-10. and buffer.local_boundary[0,0]

