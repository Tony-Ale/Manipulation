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
from rl.observations import FEATURE_SIZES, observation_space, observe


@pytest.fixture(scope='module', autouse=True)
def isolate_adapter_from_grasp_selection():
    """Test adapter contracts on one plan; native grasp search has separate validation."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('controller.grasp_posture.select_analytical_grasp', lambda scene, plan, settings: plan)
        yield


@pytest.fixture(scope="module")
def settings():
    environment = load_yaml("configs/environment.yaml")
    environment["viewer"]["mode"] = "off"
    rl = load_yaml("configs/rl.yaml")
    # These contracts exercise the flat core; Dict/group combinations have separate tests.
    for name in ("grasp_goal", "finger_contacts", "obstacle_clearance", "object_geometry", "acquisition"):
        rl["observations"][name] = False
    return environment, load_yaml("configs/controller.yaml"), rl


def nominal_case(config):
    return {"seed": 0, "object_type": "carton",
            "object_dimensions": deepcopy(config["objects"]["carton"]["dimensions"]),
            **{name: deepcopy(config["scene"][name]) for name in config["variation"]}}


@pytest.mark.parametrize('generated', [False, True])
def test_fallback_records_original_failure_stage_even_if_retry_fails(settings, monkeypatch, generated):
    import rl.env as adapter
    calls = []
    times = []

    def generator(*args, **kwargs):
        if not generated:
            raise ValueError('invalid generated grasp')
        return {}

    def controller(scene, config, **kwargs):
        calls.append(kwargs)
        times.append(scene.data.time)
        if 'grasp_generator' in kwargs:
            kwargs['grasp_generator'](scene, config)
            raise ValueError('unreachable approach')
        raise ValueError('analytical retry failed')

    monkeypatch.setattr('controller.grasp_network.generated_grasp', generator)
    monkeypatch.setattr(adapter, 'Controller', controller)
    environment, config, rl = deepcopy(settings)
    config['planning_checks'] = True
    env = ResidualEnv(environment, config, rl, case=nominal_case(environment),
                      grasp_network=object(), grasp_fallback=True)
    try:
        _, info = env.reset(seed=42)
        assert len(calls) == 2
        assert info['grasp_source'] == 'fallback'
        stage = 'approach_or_placement' if generated else 'generation'
        assert info['grasp_fallback_reason'].startswith(stage + ':')
        assert not info['plan_available'] and not info['acquired']
        assert info['error'] == 'analytical retry failed'
        assert times[0] == times[1] == env.scene.data.time
    finally:
        env.close()


@pytest.fixture(scope="module")
def baseline(settings):
    environment, controller, rl = deepcopy(settings)
    scene = Scene(environment)
    nominal = Controller(scene, controller)
    # Align this standalone-runner fixture to the RL comparison's physical horizon.
    # The runner still derives its deadline from demo + settle; production is unchanged.
    duration = rl["episode"]["episode_length"] * rl["episode"]["time_step"]
    nominal.plan.duration_seconds = duration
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

        def check_each_controller_tick(command, **kwargs):
            nonlocal checked
            step = checked
            # Actual-state IK can start outside a soft physical joint limit.
            # Compare the native-clipped inputs Scene applies, not raw setpoints.
            applied = np.clip(trace["ctrl"][step], env.scene.model.actuator_ctrlrange[:, 0],
                              env.scene.model.actuator_ctrlrange[:, 1])
            np.testing.assert_allclose(command, applied, atol=1e-14, rtol=0)
            np.testing.assert_allclose(env.target_hand, trace["target_pose"][step], atol=1e-14, rtol=0)
            native_step(command, **kwargs)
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
        names = list(FEATURE_SIZES)
        offset = sum(FEATURE_SIZES[name] for name in names[:names.index("baseline_command")])
        np.testing.assert_allclose(observation[offset:offset + 14], env.nominal_command[env.residual.actuators], rtol=1e-6)
        # Enabling extra measurements must leave the real simulator's core unchanged.
        for name in ("grasp_goal", "finger_contacts", "obstacle_clearance", "object_geometry", "acquisition"):
            env.rl_config["observations"][name] = True
        env.object_points = env.scene.geometry.sample_surface(
            env.rl_config["observations"]["point_count"])[0].astype(np.float32)
        extended = observe(env)
        assert observation_space(env.rl_config["observations"]).contains(extended)
        np.testing.assert_array_equal(extended["state"][:len(observation)], observation)
    finally:
        env.close()


def test_failed_plan_is_retained_not_resampled(settings, monkeypatch):
    import rl.env as adapter
    calls = []

    def failed(scene, config, **kwargs):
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

        def invalid(command, **kwargs):
            raise FloatingPointError("fixture: invalid physics")

        monkeypatch.setattr(env.scene, "step", invalid)
        with pytest.raises(FloatingPointError, match="invalid physics"):
            env.step(np.zeros(14))
    finally:
        env.close()


def test_runtime_infeasible_ik_is_terminal_without_fallback_or_fake_success(settings, monkeypatch):
    from controller.ik import InfeasibleIK
    from rl.reward import shaped_reward

    env = ResidualEnv(*settings, case=nominal_case(settings[0]))
    try:
        env.reset()
        previous = env._potential
        time = env.scene.data.time

        def impossible(time):
            raise InfeasibleIK("fixture: conflicting native/contact constraints")

        monkeypatch.setattr(env.controller, "command", impossible)
        observation, reward, terminated, truncated, info = env.step(np.zeros(14))
        assert terminated and not truncated
        assert info["status"] == "solver_infeasible"
        assert not info["success"] and not info["completed"]
        assert info["plan_available"]  # The original plan existed; execution failed.
        assert info["executed_control_steps"] == info["control_steps"] == 1
        assert env.scene.data.time - time == pytest.approx(env.dt)
        assert info["reward_terms"]["success"] == 0.
        assert info["reward_terms"]["effective_next_potential"] == 0.
        expected, _ = shaped_reward(previous, info["reward_terms"]["potential"],
            False, True, env.control_gamma, env.rl_config["reward"],
            collision_seconds=env.scene.unwanted_contact_seconds)
        assert reward == pytest.approx(expected)
        assert env.observation_space.contains(observation)
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(14))
        env.reset()
        assert not env._done and env.error is None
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


@pytest.mark.parametrize('before_grasp,placed,expected_cost', [
    (True, False, 0.), (False, False, -.1*7/18), (False, True, 0.)])
def test_direct_contact_cost_uses_physical_release_and_tick_aggregation(
        settings, monkeypatch, before_grasp, placed, expected_cost):
    from rl.grasp import empty_grasp_feedback
    environment, controller, rl = deepcopy(settings)
    rl['episode'] = dict(episode_length=2, time_step=.05)
    rl['reward']['contact_loss_weight'] = .1
    env = ResidualEnv(environment, controller, rl, case=nominal_case(environment))
    try:
        env.reset()
        env.controller.acquisition.ready = True  # Exercise acquired contact loss, not acquisition shaping.
        start = env.controller.plan.demonstration.events['grasp']['start_seconds']
        env.command_time = start-1. if before_grasp else start+1.
        monkeypatch.setattr(env, '_prepare_command', lambda: None)
        f = empty_grasp_feedback()
        f['contacts'][:2] = 1.
        monkeypatch.setattr('rl.env.measure_grasp', lambda *args: f)
        metrics = dict(inside=placed, supported=placed, released=False, placed=False,
                       tilt_degrees=0., linear_speed=0., angular_speed=0.)
        monkeypatch.setattr(env.scene, 'metrics', lambda *args: metrics)
        _, reward, _, _, info = env.step(np.zeros(14))
        # Five ticks out of ten total. Two contacts with no pose/security give grasp2/9.
        expected = expected_cost/5 * sum(env.control_gamma**i for i in range(5))
        assert info['reward_terms']['contact_loss'] == pytest.approx(expected)
        assert reward == pytest.approx(sum(info['reward_terms'][key] for key in (
            'success', 'shaping', 'collision', 'secure_grasp', 'contact_loss', 'slip')))
    finally:
        env.close()


def test_optional_reward_term_is_aggregated_into_info(settings, monkeypatch):
    import rl.env as adapter
    environment, controller, rl = deepcopy(settings)
    rl['episode'] = dict(episode_length=2, time_step=.05)
    ordinary = adapter.grasp_objective

    def objective(*args, **kwargs):
        return {**ordinary(*args, **kwargs), 'tilt': -.2*kwargs['time_fraction']}

    monkeypatch.setattr(adapter, 'grasp_objective', objective)
    env = ResidualEnv(environment, controller, rl, case=nominal_case(environment))
    try:
        env.reset()
        _, reward, _, _, info = env.step(np.zeros(14))
        expected = -.2/env.horizon_steps*sum(env.control_gamma**i for i in range(5))
        assert info['reward_terms']['tilt'] == pytest.approx(expected)
        assert reward == pytest.approx(sum(info['reward_terms'][key] for key in (
            'success', 'shaping', 'collision', 'secure_grasp', 'contact_loss', 'slip', 'tilt')))
    finally:
        env.close()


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
        monkeypatch.setattr(adapter, "stage_scores",
                            lambda *args, **kwargs: {"test": -float(env.steps + 1)})
        original_info = env._info

        def terminal_info(completed=False, **kwargs):
            info = original_info(completed, **kwargs)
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
