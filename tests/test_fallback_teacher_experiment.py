from types import SimpleNamespace
from copy import deepcopy

import numpy as np
import pytest
import torch
import json

from outputs.fallback_teacher_fresh_20261104 import run as experiment


@pytest.mark.parametrize('mode', ['neural', 'placement', 'grasp', 'placement_unreachable'])
def test_fallback_routes_keep_checks_off(monkeypatch, mode):
    config = dict(planning_checks=False, acquisition=dict(verification=False), analytical_placement_search=False)
    original = deepcopy(config)
    calls = []

    def controller(scene, settings, **kwargs):
        calls.append((settings.copy(),kwargs))
        if mode == 'grasp' and len(calls)==1:
            raise ValueError('native grasp IK')
        return SimpleNamespace(plan='plan',placement_report={'retained_native_valid_endpoint': True})

    report = {'retained_native_valid_endpoint':True} if mode=='neural' else {'changed':mode=='placement'}
    monkeypatch.setattr(experiment,'Controller',controller)
    monkeypatch.setattr(experiment,'adapt_plan',lambda *args:('adapted',report))
    result = experiment.teacher_controller(None,config,learned_force=True,grasp_generator='neural',duration_seconds=22.)
    assert config == original
    assert all(not c['planning_checks'] and not c['acquisition']['verification'] for c,_ in calls)
    assert result.fallback_used == dict(grasp=mode in ('grasp','placement_unreachable'),placement=mode!='neural')
    if mode=='placement':
        assert calls[-1][1]['prepared_plan']=='adapted'
        assert 'grasp_generator' not in calls[-1][1]
        assert not calls[-1][0]['analytical_placement_search']
    elif mode in ('grasp','placement_unreachable'):
        assert calls[-1][0]['analytical_placement_search']
        assert calls[-1][1]['learned_force']
        assert 'grasp_generator' not in calls[-1][1]
    else:
        assert len(calls)==1


@pytest.mark.parametrize('success,flags,accepted', [
    (True,dict(grasp=False,placement=False),False),
    (False,dict(grasp=True,placement=True),False),
    (True,dict(grasp=True,placement=False),True),
    (True,dict(grasp=False,placement=True),True),
])
def test_only_successful_fallback_labels(success,flags,accepted):
    info=dict(success=success,fallback_used=flags,grasp_example='actual executed label',grasp_label='accepted')
    assert ('grasp_example' in experiment.retain_fallback_label(info)) == accepted


def test_scene_holdout_does_not_split_duplicate_contexts():
    def sample(context):
        return np.zeros((8,128,6)),np.full(24,context,dtype=np.float32),np.zeros(39)
    samples=[sample(i) for i in (0,1,2,2,3,4,0)]
    train,held=experiment.split_replay(samples,2)
    assert held and {0,1}.issubset(train)
    assert not {samples[i][1].tobytes() for i in train} & {samples[i][1].tobytes() for i in held}


def test_generator_does_not_update_online():
    learner=object.__new__(experiment.OfflineLearner)
    assert learner.online_update(final=False) is None


def test_offline_training_keeps_baseline_and_restores_best_weights(tmp_path,monkeypatch):
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight=torch.nn.Parameter(torch.tensor(.5))
        def forward(self,points,context,target):
            return (self.weight-target[0,0]).square()
    learner=object.__new__(experiment.OfflineLearner)
    learner.network=Network()
    learner.optimizer=torch.optim.Adam(learner.network.parameters())
    learner.baseline_successes=1
    learner.config={'online_epochs':50}
    learner.replay_revision=1
    learner.save=lambda path:None
    learner.buffer=[(np.zeros((1,4,6),dtype=np.float32),np.full(24,i,dtype=np.float32),
        np.full(39,.2,dtype=np.float32)) for i in range(3)]
    original=learner.buffer
    calls=[]
    def update(epochs):
        calls.append(epochs)
        assert len(learner.buffer)==2 and learner.buffer[0] is original[0]
        with torch.no_grad():learner.network.weight.fill_(.3 if len(calls)==1 else 1.)
    learner.update=update
    monkeypatch.setattr(experiment,'ROOT',tmp_path)
    (tmp_path/'cases.json').write_text('[]')
    learner.online_update(final=True)
    assert learner.buffer is original
    assert learner.network.weight.item()==pytest.approx(.3)
    report=json.loads((tmp_path/'offline_training.json').read_text())
    assert report['selected_epoch']==25 and report['spent_epochs']==50
