"""The optional native loop preserves MuJoCo distances, witnesses and tie order."""
import mujoco
import numpy as np
import pytest

from controller.collisions import collision_limit, robot_collision_groups
from controller.native import geom_distances
from environment.config import load_yaml
from environment.scene import Scene


@pytest.mark.parametrize('kind', ['carton', 'bottle', 'mug', 'triangular_prism'])
def test_distances_and_witnesses_match_scalar_engine(kind):
    config = load_yaml('configs/environment.yaml')
    config['objects']['types'] = [kind]
    scene = Scene(config)
    groups = [*robot_collision_groups(scene.model),
              (sorted(scene.hand_geoms), sorted(scene.object_geoms))]
    pairs = np.array(collision_limit(scene.model, groups).geom_id_pairs, dtype=np.int64)
    rng = np.random.default_rng(19)
    for _ in range(5):
        scene.data.qpos[scene.joint_q] += rng.uniform(-.02, .02, len(scene.joint_q))
        mujoco.mj_kinematics(scene.model, scene.data)
        for cutoff in (np.inf, .05, 0.):
            expected = np.empty(len(pairs))
            witnesses = rng.normal(size=(len(pairs), 6))
            actual_witnesses = witnesses.copy()
            nearest = -1
            for i, (a, b) in enumerate(pairs):
                expected[i] = mujoco.mj_geomDistance(scene.model, scene.data,
                    int(a), int(b), cutoff, witnesses[i])
                if nearest < 0 or expected[i] < expected[nearest]:
                    nearest = i
            actual = np.empty_like(expected)
            selected = geom_distances(scene.model, scene.data, pairs, cutoff, actual, actual_witnesses)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual_witnesses, witnesses)
            assert selected == nearest
