"""Calibration changes arm distribution units while preserving force and physics."""
import numpy as np
import torch

from rl.force_learning import calibrate_exploration
from outputs.grasp_error_exploration_fresh_20261104.policy import arm_scales, apply_arm_scales
from test_production_integration import policy


def test_robust_scale_and_distribution_contract():
    original = np.full(7, .001)
    values = np.tile(np.arange(1, 8)*.002, (9, 1))
    expected = arm_scales(original, values)
    values[-1] = 1.e6
    np.testing.assert_array_equal(expected, arm_scales(original, values))
    model, env = policy(learn_acquisition=True)
    p = model.policy
    try:
        model.force_initial_std = p.action_net.scale.detach().cpu().tolist()
        obs = env.reset(); obs['state'][:, 198] = 1.
        tensor, _ = p.obs_to_tensor(obs)
        with torch.no_grad():
            p.action_net.weight[:7].zero_(); p.action_net.bias[:7].zero_()
            features = p.features_extractor(tensor)
            calibrate_exploration(p, features, target_std=model.force_initial_std)
            before = p.get_distribution(tensor).distribution
            mean, std = before.mean.clone(), before.stddev.clone()
            native = {k: v.clone() for k, v in p.named_buffers() if k.startswith('native_')}
            scales = arm_scales(p.action_net.scale[:7].cpu().numpy(), values)
            ratio = scales/p.action_net.scale[:7].cpu().numpy()
            apply_arm_scales(model, scales)
            calibrate_exploration(p, features, target_std=model.force_initial_std)
            after = p.get_distribution(tensor)
            torch.testing.assert_close(mean, after.distribution.mean, rtol=0., atol=0.)
            torch.testing.assert_close(std[:, 7:], after.distribution.stddev[:, 7:])
            np.testing.assert_allclose(after.distribution.stddev[:, :7].cpu().numpy()/std[:, :7].cpu().numpy(), ratio[None], rtol=1e-5)
            assert torch.isfinite(after.log_prob(after.distribution.mean)).all()
            for name, value in native.items():
                torch.testing.assert_close(value, dict(p.named_buffers())[name], rtol=0., atol=0.)
    finally:
        env.close()
