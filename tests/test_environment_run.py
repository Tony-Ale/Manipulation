"""Exercise the public baseline replay with the production settings."""

import numpy as np
import pytest

from environment.cases import prepare_sampling
from environment.config import load_yaml
from environment.run import run
from rl.config import load_config
from rl.observations import FEATURE_SIZES
from rl.seated_env import SeatedFeedbackEnv
from rl.splits import prepare_cases


@pytest.mark.integration
def test_training_episode_reproduces_in_baseline_replay_and_evaluation():
    environment = load_yaml("configs/environment.yaml")
    environment["viewer"]["mode"] = "off"
    domain = prepare_sampling(environment)
    controller = load_yaml("configs/controller.yaml")
    config = load_config()
    training = SeatedFeedbackEnv(domain, controller, config)
    try:
        observation, info = training.reset(seed=43)
        case = info["case"]
        scene = training.scene
        yaw = np.deg2rad(case["object_yaw_deg"])
        np.testing.assert_allclose(scene.pose("object")[:2, 0], [np.cos(yaw), np.sin(yaw)], atol=1e-4)
        for axis, name in enumerate(("container_x_high", "container_y_high")):
            wall = scene.model.geom(name)
            assert 2 * (wall.pos[axis] - wall.size[axis]) == pytest.approx(case["container_size"][axis])
        dimensions = sum(list(FEATURE_SIZES.values())[:list(FEATURE_SIZES).index("object_dimensions")])
        np.testing.assert_allclose(observation["state"][dimensions:dimensions + 6],
                                   [*case["object_size"], *case["container_size"]])
    finally:
        training.close()
    seed = case["seed"]
    environment["run"].update(controller="baseline", checkpoint=None, compare=False, seed=seed)
    result = run(environment, controller, config)["baseline"]
    fifth_case = prepare_cases(domain, {"seed": seed - 4, "episodes": 5})[4]
    assert case == result["case"] == fifth_case
    assert result["completed"], result.get("error")
