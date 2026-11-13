"""Analytical selection never rehearses or mutates the live episode."""
from types import SimpleNamespace
import mujoco
import numpy as np
from controller.grasp_posture import private_scene, select_analytical_grasp
from environment.config import load_yaml
from environment.scene import Scene


def test_private_scene_preserves_complete_state():
    scene = Scene(load_yaml('configs/environment.yaml'))
    trial = private_scene(scene, scene.data)
    assert trial.model is scene.model and trial.data is not scene.data
    for field in ('qpos', 'qvel', 'qacc_warmstart', 'ctrl', 'qfrc_applied'):
        np.testing.assert_array_equal(getattr(trial.data, field), getattr(scene.data, field))
    trial.data.qpos[0] += 1.
    assert trial.data.qpos[0] != scene.data.qpos[0]


def test_selection_uses_private_geometry_and_preserves_approximation(monkeypatch):
    scene = Scene(load_yaml('configs/environment.yaml'))
    plan = SimpleNamespace(grasp=dict(constraints_satisfied=False))
    before = scene.data.qpos.copy()
    def sweep(scratch, plan, settings):
        assert scratch.data is not scene.data
        scratch.data.qpos[0] += 1.
        return dict(delay_fraction=1., max_penetration=0.)
    monkeypatch.setattr('controller.grasp_posture.plan_release', sweep)
    monkeypatch.setattr(mujoco, 'mj_step', lambda *args: (_ for _ in ()).throw(AssertionError('Dynamics in planner')))
    selected = select_analytical_grasp(scene, plan, {})
    assert selected is not plan
    assert selected.grasp['withdrawal_delay_fraction'] == 1.
    assert not selected.grasp['constraints_satisfied']
    np.testing.assert_array_equal(scene.data.qpos, before)
