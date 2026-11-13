"""Observation switches, point permutation invariance and SB3 Dict integration."""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch

from rl.callbacks import observation_normalizer
from rl.config import load_config, validate_config
from rl.features import GeometryFeatures
from rl import observations
from rl.observations import FEATURE_SIZES, GROUP_SIZES, observation_space
from rl.training import build_agent, load_agent
from rl.reward import shaped_reward


def test_grouped_layout_and_switch_validation():
    settings = load_config()
    assert observation_space(settings["observations"])["state"].shape == (203,)
    assert sum(FEATURE_SIZES.values()) == 120
    assert "carton_in_robot" not in FEATURE_SIZES
    for name in ("grasp_goal", "finger_contacts", "obstacle_clearance", "object_geometry", "acquisition"):
        settings["observations"][name] = False
    assert observation_space(settings["observations"]).shape == (120,)
    settings["observations"]["core_state"] = False
    with pytest.raises(ValueError, match="at least one numerical"):
        validate_config(settings)
    settings["observations"]["grasp_goal"] = True
    assert observation_space(settings["observations"]).shape == (16,)
    settings["observations"]["object_geometry"] = True
    assert observation_space(settings["observations"])["geometry"].shape == (128, 3)
    settings["observations"]["finger_contacts"] = "yes"
    with pytest.raises(ValueError, match="switches"):
        validate_config(settings)


@pytest.mark.parametrize("section,key,value", [
    ("observations", "joint_velocity", True),
    ("observations", "point_layers", [32, 64]),
    ("policy", "point_layers", []),
    ("policy", "point_layers", [0]),
])
def test_rejects_old_observation_keys_and_invalid_point_layers(section, key, value):
    config = load_config()
    config["observations"]["acquisition"] = False
    config[section][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize("enabled", [flags for flags in product([False, True], repeat=5) if any(flags)])
@pytest.mark.parametrize("geometry", [False, True])
def test_group_order_and_disabled_computation(monkeypatch, enabled, geometry):
    """Every group combination uses only its requested measurements, in code order."""
    settings = load_config()["observations"]
    settings.update(zip(GROUP_SIZES, enabled))
    settings["object_geometry"] = geometry
    # YAML ordering must not change the policy input order.
    settings = dict(reversed(list(settings.items())))
    state = object()
    scene = SimpleNamespace(observe=Mock(return_value=state))
    helpers = {}
    for index, name in enumerate(GROUP_SIZES):
        if name != "grasp_goal":
            helpers[name] = Mock(return_value=np.full(GROUP_SIZES[name], index + 1.))
            monkeypatch.setattr(observations, name, helpers[name])

    class Controller:
        @property
        def plan(self):
            # Do not read the grasp plan when that group is disabled.
            assert settings["grasp_goal"]
            return SimpleNamespace(grasp={"object_to_hand": np.eye(4), "closing": np.zeros(7)})

    env = SimpleNamespace(scene=scene, rl_config={"observations": settings},
                          controller=Controller(), plan_available=True)
    if geometry:
        env.object_points = np.zeros((128, 3), dtype=np.float32)
    result = observations.observe(env)
    assert observation_space(settings).contains(result)
    numerical = result["state"] if geometry else result
    expected = []
    for index, name in enumerate(GROUP_SIZES):
        if name in helpers:
            assert helpers[name].call_count == int(settings[name])
        if settings[name]:
            expected.append(np.r_[observations.pose_features(np.eye(4)), np.zeros(7)]
                            if name == "grasp_goal" else np.full(GROUP_SIZES[name], index + 1.))
    np.testing.assert_array_equal(numerical, np.concatenate(expected))
    assert scene.observe.call_count == int(settings["core_state"])
    if settings["core_state"]:
        helpers["core_state"].assert_called_once_with(env, state)
    if settings["finger_contacts"]:
        helpers["finger_contacts"].assert_called_once_with(env)
    if geometry:
        assert not np.shares_memory(result["geometry"], env.object_points)


class GeometryEnv(gym.Env):
    """Cheap numerical fixture; physics integration is tested separately."""
    def __init__(self, settings):
        self.observation_space = observation_space(settings)
        self.action_space = gym.spaces.Box(-1., 1., (14,), dtype=np.float32)
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return {"state": np.zeros(self.observation_space["state"].shape, dtype=np.float32),
                "geometry": np.arange(384, dtype=np.float32).reshape(128, 3) / 1000}, {}

    def step(self, action):
        self.steps += 1
        return self.reset_observation(), float(-np.square(action).mean()), self.steps >= 4, False, {}

    def reset_observation(self):
        return {"state": np.full(self.observation_space["state"].shape, self.steps, dtype=np.float32),
                "geometry": np.arange(384, dtype=np.float32).reshape(128, 3) / 1000}


def test_point_encoder_is_permutation_invariant_and_trainable():
    settings = load_config()["observations"]
    settings["object_geometry"] = True
    space = observation_space(settings)
    encoder = GeometryFeatures(space, [16, 32])
    obs = {key: torch.as_tensor(value)[None] for key, value in GeometryEnv(settings).reset()[0].items()}
    expected = encoder(obs)
    shuffled = {**obs, "geometry": obs["geometry"][:, torch.randperm(128)]}
    torch.testing.assert_close(expected, encoder(shuffled))
    expected.sum().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in encoder.parameters())


def test_dict_training_normalization_and_checkpoint_roundtrip(tmp_path):
    config = load_config()
    config["observations"]["acquisition"] = False
    config["normalization"]["observations"] = True
    config["observations"]["object_geometry"] = True
    config["policy"]["point_layers"] = [16, 32]
    config["ppo"].update(n_steps=8, batch_size=4, n_epochs=1)
    make = lambda: GeometryEnv(config["observations"])
    model, env = build_agent(make, config)
    try:
        obs = env.reset()
        assert model.policy.features_extractor.features_dim == 186 + 32
        before = model.policy.action_net.weight.detach().clone()
        assert set(env.obs_rms) == {"state"}
        raw = make().reset()[0]
        np.testing.assert_array_equal(obs["geometry"][0], raw["geometry"])
        snapshot = observation_normalizer(env)
        frozen = snapshot(raw)
        for key in raw:
            np.testing.assert_array_equal(frozen[key], env.normalize_obs(raw)[key])
        saved_mean = deepcopy(env.obs_rms["state"].mean)
        model.learn(total_timesteps=8)
        assert not torch.equal(before, model.policy.action_net.weight)
        assert all(torch.isfinite(parameter).all() for parameter in model.policy.parameters())
        # The validation normalizer is frozen while training statistics evolve.
        np.testing.assert_array_equal(snapshot(raw)["state"], frozen["state"])
        assert not np.array_equal(saved_mean, env.obs_rms["state"].mean)
        model.save(tmp_path / "policy")
        env.save(tmp_path / "normalization.pkl")
        expected = model.predict(env.normalize_obs(raw), deterministic=True)[0]
    finally:
        env.close()
    loaded, normalized = load_agent(tmp_path, make)
    try:
        np.testing.assert_allclose(loaded.predict(normalized.normalize_obs(raw), deterministic=True)[0], expected)
    finally:
        normalized.close()


def test_raw_inputs_and_separate_exploration_survive_checkpoint(tmp_path):
    config = load_config()
    config["observations"]["acquisition"] = False
    config['normalization']['observations'] = False
    config['ppo'].update(n_steps=8, batch_size=4, n_epochs=1)
    make = lambda: GeometryEnv(config['observations'])
    model, env = build_agent(make, config)
    try:
        raw = make().reset()[0]
        raw['state'][:] = np.linspace(-100, 100, len(raw['state']))
        snapshot = observation_normalizer(env)
        for key in raw:
            np.testing.assert_array_equal(env.normalize_obs(raw)[key], raw[key])
            np.testing.assert_array_equal(snapshot(raw)[key], raw[key])
        expected = [config['policy']['log_std_init']['arm']]*7 + [config['policy']['log_std_init']['fingers']]*7
        np.testing.assert_allclose(model.policy.log_std.detach().numpy(), expected)
        assert not env.training
        count = env.ret_rms.count
        weights = model.policy.action_net.weight.detach().clone()
        model.learn(total_timesteps=8)
        assert env.ret_rms.count == count
        assert not torch.equal(weights, model.policy.action_net.weight)
        model.save(tmp_path/'policy'); env.save(tmp_path/'normalization.pkl')
    finally:
        env.close()
    loaded, env = load_agent(tmp_path, make)
    try:
        assert not env.norm_obs and not env.norm_reward
        for key in raw:
            np.testing.assert_array_equal(env.normalize_obs(raw)[key], raw[key])
        np.testing.assert_array_equal(loaded.policy.log_std.detach(), model.policy.log_std.detach())
    finally:
        env.close()


def test_collision_cost_is_time_integrated_and_can_be_disabled():
    settings = load_config()["reward"]
    clean, _ = shaped_reward(.3, .5, False, False, .998, settings)
    settings["collision_weight"] = 2.
    colliding, terms = shaped_reward(.3, .5, False, False, .998, settings, collision_seconds=.02)
    assert clean - colliding == pytest.approx(.04)
    assert terms["collision"] == pytest.approx(-.04)
    settings["collision_weight"] = 0.
    assert shaped_reward(.3, .5, False, False, .998, settings, collision_seconds=.02)[0] == clean


def test_object_velocity_is_relative_to_the_hand():
    import mujoco
    from environment.config import load_yaml
    from environment.scene import Scene
    from rl.grasp import measure_grasp
    from controller.grasp import native_hand_targets
    scene = Scene(load_yaml("configs/environment.yaml"))
    scene.data.qvel[:] = 0.
    dof = scene.model.joint("carton_free").dofadr[0]
    scene.data.qvel[dof:dof + 3] = [.1, 0., 0.]
    mujoco.mj_forward(scene.model, scene.data)
    state = scene.observe()
    opening, closing = native_hand_targets(scene)
    feedback = measure_grasp(scene, dict(opening=opening, closing=closing), .001, state)
    expected = np.array([.1, 0., 0.]) @ state["grasp"][:3, :3]
    np.testing.assert_allclose(feedback['relative_velocity'][:3], expected, atol=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["carton", "bottle", "cup", "mug", "ball"])
def test_surface_controller_and_optional_inputs_through_release(kind):
    """A finite physics rollout, not a claim that an untrained policy succeeds."""
    from environment.config import load_yaml
    from rl.env import ResidualEnv
    environment = load_yaml("configs/environment.yaml")
    environment["viewer"]["mode"] = "off"
    environment["objects"]["types"] = [kind]
    controller = load_yaml("configs/controller.yaml")
    controller["grasp"]["method"] = "surface"
    config = load_config()
    config["observations"]["acquisition"] = False
    for name in ("object_geometry", "finger_contacts", "grasp_goal", "obstacle_clearance"):
        config["observations"][name] = True
    config["reward"]["collision_weight"] = 1.
    case = {"seed": 0, "object_type": kind,
            "object_dimensions": deepcopy(environment["objects"][kind]["dimensions"]),
            **{key: deepcopy(environment["scene"][key]) for key in environment["variation"]}}
    env = ResidualEnv(environment, controller, config, case=case, learned_force=False)
    try:
        obs, info = env.reset(seed=0)
        assert info["plan_available"], info.get("error")
        assert env.observation_space.contains(obs)
        for _ in range(config["episode"]["episode_length"]):
            obs, reward, done, truncated, info = env.step(np.zeros(14, dtype=np.float32))
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            assert reward == pytest.approx(sum(info["reward_terms"][k] for k in (
                "success", "shaping", "collision", "secure_grasp", "contact_loss", "slip")))
        assert done and not truncated
        if env.source_time >= env.controller.plan.demonstration.events["release"]["start_seconds"]:
            assert env.controller.release is not None
        assert info["collision_seconds"] >= 0
    finally:
        env.close()
