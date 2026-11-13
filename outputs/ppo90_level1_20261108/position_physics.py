"""Paired execution on the position fitter's five scene-held-out examples."""
import json
import argparse
import torch
from outputs.neural70_20261103.assess import RecordedEnv, reference
from rl.env import ResidualEnv
from rl.actions import NativeResidual
from rl.training import load_agent
from .position_grip import PositionGripEnv
from .run import OUT, SOURCE


class RecordedPositionEnv(PositionGripEnv, RecordedEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        if self.plan_available:
            assert type(self.residual) is NativeResidual
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',choices=('position','delta_position'),default='position')
    args=parser.parse_args()
    torch.set_num_threads(1)
    root = OUT/'position_physics'
    root.mkdir(exist_ok=True)
    report = json.loads((OUT/'offline_initials/position/force_pretraining.json').read_text())
    held = set(report['holdout_seeds'])
    cases = [c for c in json.loads((OUT/'position_teacher/plan.json').read_text())['cases']
             if c['seed'] in held]
    assert len(cases) == 5
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    reference.ENVIRONMENT = manifest['resolved_environment']
    reference.CONTROLLER = manifest['resolved_controller']
    rows = []
    for variant, env_type in (('current', ResidualEnv), (args.candidate, PositionGripEnv)):
        initial = OUT/'offline_initials'/variant
        reference.CONFIG = json.loads((initial/'configuration.json').read_text())
        reference.ResidualEnv = RecordedEnv if variant == 'current' else RecordedPositionEnv
        model, normalizer = load_agent(initial/'checkpoints/initial', lambda: env_type(
            reference.ENVIRONMENT, reference.CONTROLLER, reference.CONFIG))
        reference.ACTOR, reference.NORMALIZER = model, normalizer
        try:
            for case in cases:
                path = root/f"{variant}_{case['seed']}.json"
                if path.exists():
                    result = json.loads(path.read_text())
                else:
                    result, _ = reference.execute(case, model.grasp_generator)
                    result.update(variant=variant, deterministic=True, ppo_updates=0,
                                  note='Position-fit holdout; control may have seen these teacher scenes')
                    reference.write(path, result)
                rows.append(result)
                reference.write(root/'summary.json', rows)
                print(variant, case['object_type'], case['seed'],
                      result['result']['success'], flush=True)
        finally:
            normalizer.close()


if __name__ == '__main__':
    main()
