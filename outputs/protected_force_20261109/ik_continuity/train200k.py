"""Fresh matched PPO run; isolated carrying IK correction and checkpoint evals."""
import json
from pathlib import Path
from unittest.mock import patch

import mink
import numpy as np
import torch

from rl.callbacks import isolated_randomness
from outputs.mug_clean_fresh_20261103 import snapshot_eval
from outputs.protected_force_20261109 import acquisition_credit12k as runner
from outputs.protected_force_20261109 import merged50k as shared
from outputs.protected_force_20261109.acquisition_credit import AcquisitionPPO
from outputs.protected_force_20261109.grasp_quality50k import GraspQualityEnv, PhysicalEpisodes, OBJECTIVE

OUT = Path('runs/merged_quality_ik_fresh200k_20261112')
CHECKPOINTS = (50176, 100352, 150528, 200704)


def attach(ik, scene, active):
    """Same validated objective, without per-tick diagnostic copies or SVDs."""
    original_step = ik.step
    original_residual = ik.posture.compute_qp_residual
    previous = None
    cost = np.zeros(scene.model.nv)
    cost[scene.joint_v[:7]] = np.sqrt(ik.settings['damping']*10.)
    continuity = mink.PostureTask(scene.model, cost=cost)

    def residual(configuration):
        a, b, mu = original_residual(configuration)
        c, d, extra = continuity.compute_qp_residual(configuration)
        return np.vstack((a, c)), np.r_[b, d], mu+extra

    def step(target, *, constraints=None):
        nonlocal previous
        if active() and previous is not None:
            continuity.set_target(previous)
            ik.posture.compute_qp_residual = residual
        else:
            ik.posture.compute_qp_residual = original_residual
        result = original_step(target, constraints=constraints)
        previous = result.copy()
        return result
    ik.step = step


class TrainingEnv(GraspQualityEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        if self.plan_available:
            attach(self.controller.ik, self.scene,
                   lambda: self.holding_failure.picked and self.controller.release is None)
        return result


def main():
    torch.set_num_threads(1)
    setup = json.loads(runner.SETUP.read_text())
    evaluate = snapshot_eval.evaluate
    original_train = AcquisitionPPO.train

    def train(model):
        original_train(model)
        if model.num_timesteps not in CHECKPOINTS:
            return
        checkpoint = OUT/'checkpoints'/f'step_{model.num_timesteps:09d}'
        if not checkpoint.exists():
            shared.save(model, model.get_env(), checkpoint.name)
        print(f'EVAL START {model.num_timesteps}', flush=True)
        with isolated_randomness(), patch.object(snapshot_eval, 'ResidualEnv', TrainingEnv):
            evaluate(OUT, setup['cases'], OUT/'evaluations'/checkpoint.name,
                     'policy', model.grasp_generator, checkpoint=checkpoint)
        print(f'EVAL COMPLETE {model.num_timesteps}', flush=True)

    with patch.object(AcquisitionPPO, 'train', train), patch.object(shared, 'Episodes', PhysicalEpisodes):
        runner.main(steps=CHECKPOINTS[-1], output=OUT, env_class=TrainingEnv,
                    objective=dict(OBJECTIVE, carrying_ik_continuity=True,
                                   continuity_weight_scale=10., checkpoints=list(CHECKPOINTS),
                                   evaluation_scenes=len(setup['cases']),
                                   evaluation_order='sequential at post-update checkpoints'))
    manifest = json.loads((OUT/'manifest.json').read_text())
    manifest.update(status='complete', evaluations_complete=list(CHECKPOINTS))
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    from outputs.protected_force_20261109.ik_continuity.train200k import main
    main()
