"""Measure finger contact and slip relative to the moving hand."""

from copy import deepcopy

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller.finger_pads import FingerPads
from environment.config import load_yaml
from environment.scene import Scene
from rl.grasp import measure_grasp


@pytest.fixture
def setup():
    scene=Scene(load_yaml('configs/environment.yaml'))
    pads=FingerPads(scene)
    contacts=[]
    for finger,pad in enumerate(pads.pads):
        point,normal=pads.world(scene.data,finger)
        contacts.append(dict(finger=finger,geom=pad['geom'],point=point,
                             normal_force=1.,friction=np.array([1.,1.]),frame=np.vstack([normal,np.zeros((2,3))])))
    return scene, pads, contacts


def measured(setup,monkeypatch,contacts):
    scene, _, _ = setup
    monkeypatch.setattr('rl.grasp.contact_state',lambda _:contacts)
    return measure_grasp(scene, .001, scene.observe())


def test_three_flat_contacts_beat_missing_edge_and_back_contact(setup,monkeypatch):
    scene, pads, contacts = setup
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


def test_object_twist_distinguishes_slip_from_common_rigid_motion(setup):
    scene, _, _ = setup
    scene.data.qvel[:]=0.
    scene.data.qvel[scene.joint_v[0]]=.2
    mujoco.mj_forward(scene.model,scene.data)
    jp,jr=np.zeros((3,scene.model.nv)),np.zeros((3,scene.model.nv))
    mujoco.mj_jacSite(scene.model,scene.data,jp,jr,scene.grasp_site)
    v,w=jp@scene.data.qvel,jr@scene.data.qvel
    obj,hand=scene.pose('object'),scene.pose('grasp')
    free=scene.model.joint('object_free').dofadr[0]
    scene.data.qvel[free:free+3]=v+np.cross(w,obj[:3,3]-hand[:3,3])
    scene.data.qvel[free+3:free+6]=obj[:3,:3].T@w
    mujoco.mj_forward(scene.model,scene.data)
    common = measure_grasp(scene, .001, scene.observe())
    np.testing.assert_allclose(common['relative_velocity'],0.,atol=1e-12)
    scene.data.qvel[free]+=.1
    scene.data.qvel[free+3]+=.2
    mujoco.mj_forward(scene.model,scene.data)
    slipping = measure_grasp(scene, .001, scene.observe())
    assert np.linalg.norm(slipping['relative_velocity'][:3])>0
    assert np.linalg.norm(slipping['relative_velocity'][3:])>0
