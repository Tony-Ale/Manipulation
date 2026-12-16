"""Check that the supervised grip transfers to the production PPO controller."""

import numpy as np
import torch

from environment.config import load_yaml
from rl.config import load_config
from rl.force_learning import fit_grip_reference, split_grip_episodes
from rl.placement_env import PlacementEnv
from rl.seated_env import SeatedFeedbackEnv
from rl.placement_training import initialize_placement_policy, save_grip_reference
from rl.training import build_grip_policy


def test_supervised_grip_becomes_a_frozen_reference(tmp_path):
    config = load_config()
    environment = load_yaml("configs/environment.yaml")
    environment["viewer"]["mode"] = "off"
    controller = load_yaml("configs/controller.yaml")
    teacher, teacher_env = build_grip_policy(lambda: PlacementEnv(environment, controller, config), config)
    rng = np.random.default_rng(7)
    try:
        bank = []
        for seed in (3, 0, 2, 1, 7, 4, 6, 5):
            state = rng.normal(0, .05, teacher.observation_space["state"].shape).astype(np.float32)
            state[105:119] = 0.  # Neutral previous arm and finger commands.
            sample = dict(state=state, action=np.linspace(-.08, .12, 7, dtype=np.float32),
                          negative=np.ones(7, np.float32), positive=np.ones(7, np.float32))
            bank.append(dict(seed=seed, family="cup" if seed < 4 else "bottle", samples=[sample]))
        training, holdout = split_grip_episodes(bank)
        assert holdout == {3, 7}
        assert sorted(row["seed"] for row in training) == [0, 1, 2, 4, 5, 6]
        fit_grip_reference(teacher, bank, epochs=2, batch_size=4)
        features = torch.from_numpy(state)[None]
        with torch.no_grad():
            grip = teacher.policy.action_net(teacher.policy.force_net(features))[:, 7:]
            grip = grip * teacher.policy.force_mean_gain
        assert torch.count_nonzero(grip)

        policy, env = initialize_placement_policy(lambda: SeatedFeedbackEnv(environment, controller, config),
                                        teacher, config, episodes=bank)
        try:
            native = policy.policy.native
            with torch.no_grad():
                reference = torch.nn.functional.linear(native.force_net(features),
                                                       native.reference_weight, native.reference_bias)
                reference = reference * native.action_net.scale[7:] * native.force_mean_gain
            torch.testing.assert_close(reference, grip)
            assert not any(p.requires_grad for p in native.force_net.parameters())
            assert native.force_net.base[0].in_features == 198
            assert native.action_net.weight.requires_grad
            path = tmp_path / 'reference.pt'
            save_grip_reference(path, native, config['policy'])
        finally:
            env.close()
    finally:
        teacher_env.close()

    # With the same seed, reference reuse must reproduce the full initialization,
    # including calibrated exploration, without any teacher data.
    config['force_learning']['reference'] = str(path)
    fresh, teacher_env = build_grip_policy(lambda: PlacementEnv(environment, controller, config), config)
    teacher_env.close()
    reused, env = initialize_placement_policy(lambda: SeatedFeedbackEnv(environment, controller, config),
                                              fresh, config)
    try:
        torch.testing.assert_close(reused.policy.state_dict(), policy.policy.state_dict(), rtol=0, atol=0)
        assert not any(p.requires_grad for p in reused.policy.native.force_net.parameters())
    finally:
        env.close()
