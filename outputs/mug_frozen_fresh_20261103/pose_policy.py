"""Experimental position units before touch; retain the learned gripping interface."""
import json
from pathlib import Path

import torch

from rl.force_policy import ForcePolicy
from rl.ppo import LoggedPPO


class PosePolicy(ForcePolicy):
    def set_learning_stage(self, stage):
        if getattr(self, 'learning_stage', None) == stage:
            return
        # Reuse the existing force stage's finger-only gradient mask. During
        # task learning its readout can adapt without changing its backbone or
        # introducing a second arm readout alongside arm_delta.
        super().set_learning_stage('force' if stage == 'task' else stage)
        if stage in ('force', 'task'):
            # An imperfect neural grasp needs a trainable pre-contact policy.
            # These existing modules affect fingers before touch; grip uses its
            # separate force representation and readout, as before.
            modules = [self.task_net] if stage == 'task' or self.learn_acquisition else []
            if self.learn_acquisition:
                modules.append(self.position_head)
            if stage == 'task':
                modules += [self.arm_delta, self.release_delta]
            for module in modules:
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad_(True)
            self.learning_stage = stage
            self.optimizer = self.optimizer_class(
                [p for p in self.parameters() if p.requires_grad],
                lr=self.optimizer.param_groups[0]['lr'], **self.optimizer_kwargs)

    def set_phase(self, observation):
        super().set_phase(observation)
        # A joint-position residual uses the configured normalized action scale,
        # rather than the displacement equivalent of motor friction / servo gain.
        self.position_scale = self.action_net.scale[7:].expand_as(self.position_scale)
        gain = self.action_dist.phase_gain
        self.action_dist.phase_gain = torch.cat((gain[:, :7], torch.where(
            self.acquired, gain[:, 7:], torch.ones_like(gain[:, 7:]))), dim=1)


def check():
    """Check phase units on a training observation, without a rollout or update."""
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    run = Path('runs') / root.name
    checkpoint = run / 'checkpoints/step_000025000/policy.zip'
    model = LoggedPPO.load(checkpoint, device='cpu')
    original = model.policy
    candidate = PosePolicy(model.observation_space, model.action_space, model.lr_schedule,
                           use_sde=model.use_sde, **model.policy_kwargs)
    candidate.load_state_dict(original.state_dict())
    episodes = torch.load(run / 'bootstrap/force_teacher.pt', weights_only=True)
    row = next(e['samples'][0] for e in episodes if e['samples'])
    obs = {key: row[key].unsqueeze(0).clone() for key in ('state', 'geometry')}
    obs['state'][:, 102] = .2
    with torch.no_grad():
        obs['state'][:, 198] = 1.
        a, b = [p.get_distribution(obs).distribution for p in (original, candidate)]
        torch.testing.assert_close(a.mean, b.mean, rtol=0, atol=0)
        torch.testing.assert_close(a.stddev, b.stddev, rtol=0, atol=0)
        obs['state'][:, 198] = 0.
        a, b = [p.get_distribution(obs).distribution for p in (original, candidate)]
        torch.testing.assert_close(a.mean[:, :7], b.mean[:, :7], rtol=0, atol=0)
        torch.testing.assert_close(a.stddev[:, :7], b.stddev[:, :7], rtol=0, atol=0)
        assert torch.all(b.stddev[:, 7:] > a.stddev[:, 7:])
        ratio = (b.stddev[:, 7:] / a.stddev[:, 7:]).tolist()
        assert torch.isfinite(b.log_prob(b.mean)).all()
        candidate.position_head.weight.zero_()
        candidate.position_head.bias.zero_()
        assert torch.count_nonzero(candidate.get_distribution(obs).distribution.mean[:, 7:]) == 0
    candidate.set_learning_stage('force')
    candidate.zero_grad(set_to_none=True)
    candidate.get_distribution(obs).distribution.mean[:, 7:].sum().backward()
    assert candidate.position_head.weight.grad.abs().sum() > 0
    assert candidate.action_net.weight.grad is None or torch.count_nonzero(candidate.action_net.weight.grad[7:]) == 0
    candidate.set_learning_stage('task')
    assert candidate.action_net.weight.requires_grad
    assert candidate.position_head.weight.requires_grad
    assert not any(p.requires_grad for p in candidate.force_net.parameters())
    obs['state'][:, 198] = 1.
    candidate.zero_grad(set_to_none=True)
    candidate.get_distribution(obs).distribution.mean.sum().backward()
    assert torch.count_nonzero(candidate.action_net.weight.grad[:7]) == 0
    assert candidate.action_net.weight.grad[7:].abs().sum() > 0
    result = dict(scope='Phase-unit contract, not physical success or evidence for90%',
                  active_grip_distribution_unchanged=True, arm_distribution_unchanged=True,
                  precontact_std_ratio=ratio, zero_position_head_preserves_nominal_fingers=True,
                  acquisition_gradient_present_in_first_stage=True, force_backbone_still_protected=True,
                  grip_readout_learns_during_movement=True, duplicate_arm_readout_masked=True)
    (root / 'pose_units_check.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    check()
