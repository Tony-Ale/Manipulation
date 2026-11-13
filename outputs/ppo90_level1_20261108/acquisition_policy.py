"""Calibrate pre-contact finger learning units; keep holding/release units intact."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
import rl.training as training
from .candidate import JointPolicy,DenseEnv
from .rehearsal import RehearsalPPO
from . import run


class AcquisitionPolicy(JointPolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('precontact_gain',torch.ones(7,device=self.device))

    def set_phase(self,observation):
        super().set_phase(observation)
        self.position_scale=self.position_scale*self.precontact_gain
        self.action_dist.phase_gain[:,7:]=torch.where(self.acquired,
            self.action_dist.phase_gain[:,7:],self.precontact_gain)


BUILD=run.build


def build(*args,**kwargs):
    model,env=BUILD(*args,**kwargs)
    calibration=json.loads((run.OUT/'acquisition_units.json').read_text())
    model.policy.precontact_gain.copy_(torch.tensor(calibration['gain'],device=model.device))
    return model,env


if __name__=='__main__':
    with patch.object(run,'build',build),patch.object(training,'LoggedPPO',RehearsalPPO):
        run.main(policy_type=AcquisitionPolicy,env_type=DenseEnv,
                 run=Path('runs/ppo90_level1_acquisition_20261108'))
