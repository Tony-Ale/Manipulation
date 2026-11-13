"""Native pad semantics and relative motion; no task-success shortcuts or training."""
from copy import deepcopy

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller.finger_pads import FingerPads
from controller.grasp import native_hand_targets
from environment.config import load_yaml
from environment.scene import Scene
from rl.grasp import measure_grasp


@pytest.fixture
def setup():
    scene=Scene(load_yaml('configs/environment.yaml'))
    opening,closing=native_hand_targets(scene)
    grasp=dict(opening=opening,closing=closing)
    pads=FingerPads(scene,opening,closing)
    contacts=[]
    for finger,pad in enumerate(pads.pads):
        point,normal=pads.world(scene.data,finger)
        contacts.append(dict(finger=finger,geom=pad['geom'],point=point,
                             normal_force=1.,friction=np.array([1.,1.]),frame=np.vstack([normal,np.zeros((2,3))])))
    return scene,grasp,pads,contacts


def measured(setup,monkeypatch,contacts):
    scene,grasp,*_=setup
    monkeypatch.setattr('rl.grasp.contact_state',lambda _:contacts)
    return measure_grasp(scene,grasp,.001,scene.observe())


def test_three_flat_contacts_beat_missing_edge_and_back_contact(setup,monkeypatch):
    scene,_,pads,contacts=setup
    correct=measured(setup,monkeypatch,contacts)
    np.testing.assert_allclose(correct['alignment'],1.)
    np.testing.assert_array_equal(correct['contacts'],1.)
    np.testing.assert_array_equal(correct['inner_load'],1.)
    missing=measured(setup,monkeypatch,contacts[:2])
    assert missing['alignment'].mean()==pytest.approx(2/3)
    np.testing.assert_array_equal(missing['inner_load'],[1., 1., 0.])
    for angle in (np.pi/4,np.pi):
        changed=deepcopy(contacts)
        pad=pads.pads[2]
        axis=scene.data.xmat[pad['body']].reshape(3,3)@pad['tangent'][:,0]
        changed[2]['frame'][0]=Rotation.from_rotvec(axis*angle).apply(changed[2]['frame'][0])
        assert measured(setup,monkeypatch,changed)['alignment'][2]<correct['alignment'][2]
    edge=deepcopy(contacts)
    pad=pads.pads[2]
    edge[2]['point']+=scene.data.xmat[pad['body']].reshape(3,3)@pad['tangent'][:,0]
    assert measured(setup,monkeypatch,edge)['alignment'][2]==0.


def test_more_force_does_not_increase_grasp_quality(setup,monkeypatch):
    contacts=setup[-1]
    before=measured(setup,monkeypatch,contacts)
    for contact in contacts:contact['normal_force']*=100
    after=measured(setup,monkeypatch,contacts)
    np.testing.assert_allclose(before['alignment'],after['alignment'])
    for contact in contacts:contact['normal_force']=0.
    unloaded=measured(setup,monkeypatch,contacts)
    np.testing.assert_array_equal(unloaded['alignment'],0.)
    np.testing.assert_array_equal(unloaded['contacts'],0.)


def test_object_twist_distinguishes_slip_from_common_rigid_motion(setup):
    scene,grasp,*_=setup
    scene.data.qvel[:]=0.
    scene.data.qvel[scene.joint_v[0]]=.2
    mujoco.mj_forward(scene.model,scene.data)
    jp,jr=np.zeros((3,scene.model.nv)),np.zeros((3,scene.model.nv))
    mujoco.mj_jacSite(scene.model,scene.data,jp,jr,scene.grasp_site)
    v,w=jp@scene.data.qvel,jr@scene.data.qvel
    obj,hand=scene.pose('carton'),scene.pose('grasp')
    free=scene.model.joint('carton_free').dofadr[0]
    scene.data.qvel[free:free+3]=v+np.cross(w,obj[:3,3]-hand[:3,3])
    scene.data.qvel[free+3:free+6]=obj[:3,:3].T@w
    mujoco.mj_forward(scene.model,scene.data)
    common=measure_grasp(scene,grasp,.001,scene.observe())
    np.testing.assert_allclose(common['relative_velocity'],0.,atol=1e-12)
    scene.data.qvel[free]+=.1
    scene.data.qvel[free+3]+=.2
    mujoco.mj_forward(scene.model,scene.data)
    slipping=measure_grasp(scene,grasp,.001,scene.observe())
    assert np.linalg.norm(slipping['relative_velocity'][:3])>0
    assert np.linalg.norm(slipping['relative_velocity'][3:])>0


def test_measurement_preserves_physics_state_and_layout(setup):
    scene,grasp,*_=setup
    before=[scene.data.qpos.copy(),scene.data.qvel.copy(),scene.data.ctrl.copy(),scene.data.time]
    result=measure_grasp(scene,grasp,.001,scene.observe())
    assert result['features'].shape==(33,)
    assert np.isfinite(result['features']).all()
    pads=setup[2]
    for finger in range(3):
        point,normal=pads.world(scene.data,finger)
        features=result['features'][finger*9:(finger+1)*9]
        obj=scene.pose('carton')
        np.testing.assert_allclose(features[:3],(point-obj[:3,3])@obj[:3,:3])
        np.testing.assert_allclose(features[3:6],normal@obj[:3,:3])
    for a,b in zip(before,[scene.data.qpos,scene.data.qvel,scene.data.ctrl,scene.data.time]):
        np.testing.assert_array_equal(a,b)


def test_native_load_support_is_graded_and_saturates_at_object_weight(setup, monkeypatch):
    contacts = setup[-1]
    for contact in contacts:
        normal = contact['frame'][0]
        tangent = np.eye(3)[np.argmin(abs(normal))]
        tangent -= normal*(tangent @ normal)
        tangent /= np.linalg.norm(tangent)
        contact['frame'] = np.array([normal,tangent,np.cross(normal,tangent)])
        contact['normal_force'] = .0001
    weak = measured(setup,monkeypatch,contacts)['load_support']
    for contact in contacts:contact['normal_force'] *= 1e6
    firm = measured(setup,monkeypatch,contacts)['load_support']
    for contact in contacts:contact['normal_force'] *= 100.
    assert 0. <= weak < firm == measured(setup,monkeypatch,contacts)['load_support'] == 1.
