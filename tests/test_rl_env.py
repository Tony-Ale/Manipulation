"""Residual adapter contracts, frozen-baseline equivalence and real success scoring."""

from copy import deepcopy

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from controller.pipeline import Controller
from controller.diagnostics import execute
from environment.config import load_yaml
from environment.model import ARM_NAMES, HAND_NAMES
from environment.scene import Scene
from environment.visualization.config import VisualizationConfig
from environment.visualization.session import Visualizer
from rl.actions import NativeResidual
from rl.env import ResidualEnv
from rl.observations import FEATURE_SIZES, observe


@pytest.fixture(scope="module")
def settings():
    environment = load_yaml("configs/environment.yaml")
    environment["viewer"]["mode"] = "off"
    return (environment, load_yaml("configs/controller.yaml"),
            load_yaml("configs/rl.yaml"))


def nominal_case(config):
    return {"seed": 0, **{name: deepcopy(config["scene"][name]) for name in config["variation"]}}


@pytest.fixture(scope="module")
def baseline(settings):
    environment, controller, rl = deepcopy(settings)
    scene = Scene(environment)
    nominal = Controller(scene, controller)
    # Align this standalone-runner fixture to the RL comparison's physical horizon.
    # The runner still derives its deadline from demo + settle; production is unchanged.
    duration = rl["episode"]["episode_length"] * rl["episode"]["time_step"]
    times = nominal.plan.demonstration.times
    environment["evaluation"]["settle_seconds"] = np.nextafter(duration, -np.inf) - (times[-1] - times[0])
    with Visualizer(scene.model, scene.data, VisualizationConfig(**environment["viewer"])) as viewer:
        return execute(scene, nominal, viewer)


def test_native_bounds_and_action_semantics(settings):
    scene = Scene(settings[0])
    residual = NativeResidual(scene)
    base = scene.data.ctrl.copy()
    zeros = residual.apply(base, np.zeros(14))
    # The upstream standing keyframe rounds one thumb angle outside its native
    # range. Compare the input Scene would apply, not that raw keyframe value.
    np.testing.assert_array_equal(zeros, np.clip(base, scene.model.actuator_ctrlrange[:, 0],
                                                scene.model.actuator_ctrlrange[:, 1]))
    np.testing.assert_allclose(residual.apply(base, np.ones(14))[residual.actuators], residual.upper)
    np.testing.assert_allclose(residual.apply(base, -np.ones(14))[residual.actuators], residual.lower)
    for i, name in enumerate(ARM_NAMES + HAND_NAMES):
        assert residual.lower[i] == max(scene.model.joint(name).range[0], scene.model.actuator(name).ctrlrange[0])
        assert residual.upper[i] == min(scene.model.joint(name).range[1], scene.model.actuator(name).ctrlrange[1])
    rng = np.random.default_rng(4)
    for _ in range(30):
        command = residual.apply(base, rng.uniform(-1, 1, 14))[residual.actuators]
        assert np.all(command >= residual.lower) and np.all(command <= residual.upper)
    for bad in (np.zeros(13), np.full(14, 1.01), np.full(14, np.nan)):
        with pytest.raises(ValueError, match="residual"):
            residual.apply(base, bad)


@pytest.mark.integration
@pytest.mark.parametrize("time_step", [.05, .01])
def test_zero_residual_matches_every_baseline_state_and_final_score(settings, baseline, time_step, monkeypatch):
    expected, trace = baseline
    environment, controller, rl = deepcopy(settings)
    duration = rl["episode"]["episode_length"] * rl["episode"]["time_step"]
    rl["episode"] = {"time_step": time_step, "episode_length": round(duration / time_step)}
    env = ResidualEnv(environment, controller, rl, case=nominal_case(environment))
    try:
        observation, initial = env.reset(seed=12)
        assert initial["plan_available"] and not initial["success"]
        assert env.observation_space.contains(observation)
        assert env.horizon_steps == len(trace["time"])
        checked = 0
        native_step = env.scene.step

        def check_each_controller_tick(command):
            nonlocal checked
            step = checked
            np.testing.assert_allclose(command, trace["ctrl"][step], atol=1e-14, rtol=0)
            np.testing.assert_allclose(env.target_hand, trace["target_pose"][step], atol=1e-14, rtol=0)
            native_step(command)
            np.testing.assert_array_equal(env.scene.data.qpos, trace["qpos"][step])
            np.testing.assert_array_equal(env.scene.pose("carton"), trace["object_pose"][step])
            assert env.scene.data.time == trace["time"][step]
            checked += 1

        monkeypatch.setattr(env.scene, "step", check_each_controller_tick)
        for decision in range(int(np.ceil(len(trace["time"]) / env.control_steps_per_action))):
            previous_steps = env.steps
            observation, reward, terminated, truncated, info = env.step(np.zeros(14))
            assert np.isfinite(reward) and env.observation_space.contains(observation)
            assert not truncated
            assert info["policy_steps"] == decision + 1
            assert info["control_steps"] == checked
            assert info["executed_control_steps"] == min(env.control_steps_per_action, len(trace["time"]) - previous_steps)
            assert terminated == (checked == len(trace["time"]))
            if not terminated:
                assert not info["success"] and info["reward_terms"]["success"] == 0
        assert checked == len(trace["time"])
        assert info["success"] == expected["success"]
        assert info["final_graph_match"] == expected["final_graph_match"]
        assert info["stable_seconds"] == expected["stable_seconds"]
        assert info["metrics"] == expected["metrics"]
        assert info["reward_terms"]["effective_next_potential"] == 0
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(14))
    finally:
        env.close()


def test_reset_uses_configured_seed_and_advances_its_private_stream(settings):
    env = ResidualEnv(*settings)
    expected_rng = np.random.default_rng(settings[2]["seed"])
    try:
        first, info = env.reset()
        case = deepcopy(info["case"])
        assert case["seed"] == int(expected_rng.integers(0, 2**32))
        second, info = env.reset(seed=settings[2]["seed"])
        assert info["case"] == case
        np.testing.assert_array_equal(first, second)
        _, next_info = env.reset()
        assert next_info["case"]["seed"] == int(expected_rng.integers(0, 2**32))
    finally:
        env.close()


def test_observations_hide_exact_dynamics_and_include_next_command(settings):
    env = ResidualEnv(*settings, case=nominal_case(settings[0]))
    try:
        observation, _ = env.reset()
        assert observation.shape == (sum(FEATURE_SIZES.values()),)
        env.scene.parameters["carton_mass"] *= 2
        env.scene.parameters["sliding_friction"] *= 3
        np.testing.assert_array_equal(observe(env), observation)
        offset = sum(FEATURE_SIZES[name] for name in list(FEATURE_SIZES)[:7])
        np.testing.assert_allclose(observation[offset:offset + 14], env.nominal_command[env.residual.actuators], rtol=1e-6)
    finally:
        env.close()


def test_failed_plan_is_retained_not_resampled(settings, monkeypatch):
    import rl.env as adapter
    calls = []

    def failed(scene, config):
        calls.append(scene.parameters)
        raise ValueError("fixture: pregrasp IK did not converge")

    monkeypatch.setattr(adapter, "Controller", failed)
    env = ResidualEnv(*settings, case=nominal_case(settings[0]))
    try:
        observation, info = env.reset()
        time = env.scene.data.time
        assert not info["plan_available"] and len(calls) == 1
        assert env.observation_space.contains(observation)
        _, reward, terminated, truncated, info = env.step(np.zeros(14))
        assert terminated and not truncated and reward == 0
        assert not info["success"] and not info["completed"]
        assert env.scene.data.time == time and len(calls) == 1
        assert "pregrasp" in info["error"]
        assert info["policy_steps"] == 1 and info["executed_control_steps"] == 0
    finally:
        env.close()


def test_invalid_physics_is_not_a_training_failure_transition(settings, monkeypatch):
    env = ResidualEnv(*settings, case=nominal_case(settings[0]))
    try:
        env.reset()

        def invalid(command):
            raise FloatingPointError("fixture: invalid physics")

        monkeypatch.setattr(env.scene, "step", invalid)
        with pytest.raises(FloatingPointError, match="invalid physics"):
            env.step(np.zeros(14))
    finally:
        env.close()


def test_actor_actions_do_not_resynchronize_nominal_ik(settings):
    env = ResidualEnv(*settings, case=nominal_case(settings[0]))
    scene = Scene(settings[0])
    baseline = Controller(scene, settings[1])
    try:
        env.reset()
        baseline.command(env.command_time)
        # Enter IK-driven carrying on both independent nominal configurations.
        # The actual RL scene can differ; the nominal joint-reference generator cannot.
        env.steps = int(5. / env.dt)
        env._prepare_command()
        expected, _ = baseline.command(env.command_time)
        np.testing.assert_allclose(env.nominal_command, expected)
        next_time = env.command_time
        env.step(np.full(14, .01))
        for tick in range(1, env.control_steps_per_action + 1):
            expected, _ = baseline.command(next_time + tick * env.dt)
        np.testing.assert_allclose(env.nominal_command, expected, atol=1e-12)
        assert not np.array_equal(env.last_command, expected)
    finally:
        env.close()


def test_gymnasium_sb3_contract_without_training(settings):
    env = ResidualEnv(*settings, case=nominal_case(settings[0]))
    try:
        check_env(env, warn=True, skip_render_check=True)
    finally:
        env.close()


def test_task_policy_builds_with_zero_mean_and_no_learning(settings):
    from rl.training import build_agent

    model, vector = build_agent(lambda: ResidualEnv(*settings, case=nominal_case(settings[0])), settings[2])
    try:
        observation = vector.reset()
        action, _ = model.predict(observation, deterministic=True)
        assert observation.shape == (1, sum(FEATURE_SIZES.values()))
        assert action.shape == (1, 14)
        np.testing.assert_array_equal(action, 0)
        vector.step(action)
        assert model.num_timesteps == 0
    finally:
        vector.close()


@pytest.mark.parametrize("time_step", [1 / 30, .005])
def test_policy_period_must_fit_whole_controller_ticks(settings, time_step):
    environment, controller, rl = deepcopy(settings)
    rl["episode"]["time_step"] = time_step
    with pytest.raises(ValueError, match="positive integer multiple"):
        ResidualEnv(environment, controller, rl)


@pytest.mark.parametrize("success", [False, True])
def test_configured_episode_preserves_discounted_terminal_reward(settings, monkeypatch, success):
    """Two configured actions each take five ticks; only the deadline pays success."""
    import rl.env as adapter

    environment, controller, rl = deepcopy(settings)
    rl["episode"] = {"episode_length": 2, "time_step": .05}
    env = ResidualEnv(environment, controller, rl, case=nominal_case(environment))
    try:
        env.reset()
        initial_time = env.scene.data.time
        assert env.horizon_steps == 10  # Explicit config, independent of demo + settle.
        names = list(FEATURE_SIZES)
        remaining_index = sum(FEATURE_SIZES[name] for name in names[:names.index("progress_remaining_stability")]) + 1
        assert observe(env)[remaining_index] == 1.
        env._potential = -1.
        monkeypatch.setattr(adapter, "potential", lambda *args, **kwargs: -float(env.steps + 1))
        original_info = env._info

        def terminal_info(completed=False):
            info = original_info(completed)
            info["success"] = info["is_success"] = bool(completed and success)
            return info

        monkeypatch.setattr(env, "_info", terminal_info)
        _, first_reward, terminal, truncated, first = env.step(np.zeros(14))
        assert not terminal and not truncated and first["executed_control_steps"] == 5
        assert first_reward == pytest.approx(rl["reward"]["shaping_scale"] * (rl["ppo"]["gamma"] * -6. + 1.))
        assert observe(env)[remaining_index] == .5
        _, final_reward, terminal, truncated, final = env.step(np.zeros(14))
        assert terminal and not truncated and final["executed_control_steps"] == 5
        assert env.steps == 10 and env.policy_steps == 2
        assert observe(env)[remaining_index] == 0.
        assert final["reward_terms"]["effective_next_potential"] == 0.
        assert final_reward == pytest.approx(sum(final["reward_terms"][key] for key in ("success", "shaping")))
        discounted_return = first_reward + rl["ppo"]["gamma"] * final_reward
        assert discounted_return == pytest.approx(
            rl["reward"]["shaping_scale"] + env.control_gamma ** 9 * rl["reward"]["success"] * success)
        assert env.scene.data.time - initial_time == pytest.approx(.1)
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(14))
    finally:
        env.close()
