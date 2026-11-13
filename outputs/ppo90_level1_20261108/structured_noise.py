"""Full joint control, data-correlated acquisition noise; no command projection.

EigenDEXplore (arxiv2610.07681) motivates mixing independent/coordinated noise
at matched variance. This adaptation uses our baseline data and existing gSDE,
with fixed correlation rather than separate learned eigen variances.
"""
import json
from pathlib import Path
from unittest.mock import patch
import torch
import rl.training as training
from rl.force_policy import PhaseNoise
from .acquisition_policy import AcquisitionPolicy,build as acquisition_build
from .balanced import BalancedEnv
from .goal_callback import GoalCallback
from .rehearsal import RehearsalPPO
from . import run


class CorrelatedNoise(PhaseNoise):
    def proba_distribution(self,*args,**kwargs):
        super().proba_distribution(*args,**kwargs)
        normal=self.distribution
        self.fingers=torch.distributions.MultivariateNormal(normal.mean[:,7:],
            scale_tril=normal.stddev[:,7:,None]*self.factor)
        return self

    def get_noise(self,latent):
        noise=super().get_noise(latent)
        std=self.distribution.stddev[:,7:]
        correlated=torch.bmm(self.factor,(noise[:,7:]/std).unsqueeze(-1)).squeeze(-1)*std
        fingers=torch.where(self.acquired,noise[:,7:],correlated)
        return torch.cat((noise[:,:7],fingers),dim=1)

    def log_prob(self,actions):
        return self.distribution.log_prob(actions)[:,:7].sum(1)+self.fingers.log_prob(actions[:,7:])

    def entropy(self):
        return self.distribution.entropy()[:,:7].sum(1)+self.fingers.entropy()


class StructuredPolicy(AcquisitionPolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('precontact_cholesky',torch.eye(7,device=self.device))
        epsilon=self.action_dist.epsilon
        self.action_dist=CorrelatedNoise(14,full_std=True,use_expln=False,squash_output=False,
                                        learn_features=False,epsilon=epsilon)
        # Initialize the replacement cache without shifting the matched run's RNG.
        devices=[self.device.index] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            self.reset_noise()

    def set_phase(self,observation):
        super().set_phase(observation)
        self.action_dist.acquired=self.acquired
        identity=torch.eye(7,device=self.device)
        self.action_dist.factor=torch.where(self.acquired[:,:,None],identity,self.precontact_cholesky)


def build(*args,**kwargs):
    model,env=acquisition_build(*args,**kwargs)
    calibration=json.loads((run.OUT/'acquisition_units.json').read_text())
    correlation=torch.tensor(calibration['correlation'],device=model.device,dtype=torch.float32)
    mixture=.5*torch.eye(7,device=model.device)+.5*correlation
    model.policy.precontact_cholesky.copy_(torch.linalg.cholesky(mixture))
    return model,env


if __name__=='__main__':
    with patch.object(run,'build',build),patch.object(training,'LoggedPPO',RehearsalPPO), \
         patch.object(run,'Callback',GoalCallback):
        run.main(policy_type=StructuredPolicy,env_type=BalancedEnv,
                 run=Path('runs/ppo90_level1_structured_20261108'))
