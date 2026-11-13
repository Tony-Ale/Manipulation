"""Equivalent mean parameterization in normalized action units, for side tests."""
import torch


@torch.no_grad()
def condition_mean(policy):
    scale = policy.action_net.scale.clone()
    policy.action_net.weight.mul_(scale[:, None])
    policy.action_net.bias.mul_(scale)
    for name in ('arm_delta', 'acquisition_arm'):
        head = getattr(policy, name, None)
        if head is not None:
            head.weight.mul_(scale[:7, None])
            head.bias.mul_(scale[:7])
    policy.position_head.weight.mul_(scale[7:, None])
    policy.position_head.bias.mul_(scale[7:])
    if hasattr(policy, 'reference_weight'):
        policy.reference_weight.mul_(scale[7:, None])
        policy.reference_bias.mul_(scale[7:])
    policy.action_net.scale.fill_(1.)
    # Optimizer moments belong to the former parameter units.
    policy.optimizer.state.clear()
