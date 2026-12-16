"""Rewards for acquiring, holding, and placing an object."""

from types import SimpleNamespace

import numpy as np
import pytest
from stable_baselines3.common.logger import Logger

from environment.config import load_yaml
from rl.callbacks import TrainingCallback
from rl.config import load_config
from rl.grasp import empty_grasp_feedback
from rl.reward import grasp_objective, grasp_terms, potential_terms, shaped_reward, stage_scores


@pytest.fixture
def settings():
    return load_config()["reward"]


@pytest.fixture
def criteria():
    return load_yaml("configs/environment.yaml")["evaluation"]


def make_contact(feedback):
    feedback["alignment"][:] = 1.
    feedback["contacts"][:] = 1.
    feedback["pad_approach"][:] = 1.
    feedback["load_support"] = 1.
    feedback["inner_load"][:] = 1.


def test_acquisition_and_loss_have_opposite_reward_signs(criteria, settings):
    feedback = empty_grasp_feedback()
    scene = SimpleNamespace(geometry=SimpleNamespace(kind="carton"),
                            parameters={"object_size": [.128, .089, .04]},
                            config={"evaluation": criteria})
    pose = np.eye(4)
    metrics = {"inside": False, "supported": False, "released": True,
               "linear_speed": 0., "angular_speed": 0., "tilt_degrees": 0.}

    def score():
        terms = potential_terms(scene, None, 0., grasp_feedback=feedback, observation={"object": pose},
                                desired_object=pose, metrics=metrics)
        return max(stage_scores(terms, settings).values())

    before = score()
    make_contact(feedback)
    after = score()
    assert after > before
    assert shaped_reward(before, after, False, False, .998, settings)[0] > 0
    assert shaped_reward(after, before, False, False, .998, settings)[0] < 0


def test_direct_grasp_reward_prefers_firm_retention_and_costs_missing_fingers(criteria, settings):
    feedback = empty_grasp_feedback()
    make_contact(feedback)

    def score():
        terms = grasp_terms(feedback, criteria)
        return grasp_objective(terms, settings, hold_required=True, time_fraction=.1)

    firm = score()
    assert firm["secure_grasp"] > 0 and firm["contact_loss"] == 0
    feedback['inner_load'][:] = [.76, .61, .10]
    assert 0 < score()['secure_grasp'] < firm['secure_grasp']
    feedback['relative_velocity'][0] = criteria['linear_speed']
    slipping = score()['secure_grasp']
    feedback['relative_velocity'][0] = 0.
    assert slipping < score()['secure_grasp']
    feedback['contacts'][2] = feedback['alignment'][2] = feedback['inner_load'][2] = 0.
    missing = score()
    assert missing["secure_grasp"] == 0 and missing["contact_loss"] < 0


def test_only_actual_terminal_success_receives_success_bonus(settings):
    for terminated, success, expected in ((False, True, 0.), (True, False, 0.), (True, True, 1.)):
        _, terms = shaped_reward(.8, 1., success, terminated, .998, settings)
        assert terms["success"] == expected
        assert terms["effective_next_potential"] == (0 if terminated else 1.)
    settings["shaping_scale"] = 0.
    assert shaped_reward(.8, 1., False, True, .998, settings)[0] == 0


def test_logged_placement_components_sum_to_the_episode_return(tmp_path):
    config = load_config()
    config["validation"].update(seed=1, episodes=1)
    callback = TrainingCallback(None, [{'seed': 1}], config, tmp_path)
    raw = iter([.25, -.5, 0.])
    env = SimpleNamespace(num_envs=1, get_original_reward=lambda: [next(raw)])
    logger = Logger(None, [])
    model = SimpleNamespace(n_steps=2, num_timesteps=0, _total_timesteps=2, get_env=lambda: env, logger=logger)
    callback.init_callback(model)
    callback.on_training_start({}, {})
    for done, terms in [(False, {'dense_progress': .25}), (True, {'shaping': .5, 'execution_failure': -1.})]:
        callback.locals = {'dones': [done], 'infos': [{'reward_terms': {'potential': 0., **terms}}]}
        callback._record_episode()
    metrics = logger.name_to_value
    assert metrics['reward/dense_progress_mean'] == .125
    assert metrics['reward/execution_failure_mean'] == -.5
    assert metrics['rollout/dense_progress_return_mean'] == .25
    assert metrics['rollout/execution_failure_return_mean'] == -1.
    assert sum(callback.episode_terms.values()) == metrics['rollout/raw_return_mean'] == -.25
    callback.locals = {'dones': [True], 'infos': [{'reward_terms': {'potential': 0.}}]}
    callback._record_episode()
    assert all(value == 0. for value in callback.episode_terms.values())
