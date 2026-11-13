"""Restore first-stage force-feature learning used by the successful experiment."""
from outputs.mug_frozen_fresh_20261103.pose_policy import PosePolicy


class LearningForcePolicy(PosePolicy):
    def set_learning_stage(self, stage):
        super().set_learning_stage(stage)
        enabled = stage in ('joint', 'force')
        changed = any(p.requires_grad != enabled for p in self.force_net.parameters())
        for parameter in self.force_net.parameters():
            parameter.requires_grad_(enabled)
        if changed:
            self.optimizer = self.optimizer_class(
                [p for p in self.parameters() if p.requires_grad],
                lr=self.optimizer.param_groups[0]['lr'], **self.optimizer_kwargs)
