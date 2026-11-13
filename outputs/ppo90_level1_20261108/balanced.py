"""Add bounded progress while retaining all original grasp-objective proportions."""
from pathlib import Path
from unittest.mock import patch
import rl.training as training
from rl.env import ResidualEnv
from . import run
from .acquisition_policy import AcquisitionPolicy,build
from .rehearsal import RehearsalPPO
from .goal_callback import GoalCallback


class BalancedEnv(ResidualEnv):
    reward_description='Original reward plus stage_score/episode_length; original weights retained'

    def step(self,action):
        observation,reward,terminated,truncated,info=super().step(action)
        dense=max(info['stage_scores'].values())/self.rl_config['episode']['episode_length']
        info['reward_terms']['dense_progress']=dense
        return observation,reward+dense,terminated,truncated,info


if __name__=='__main__':
    with patch.object(run,'build',build),patch.object(training,'LoggedPPO',RehearsalPPO), \
         patch.object(run,'Callback',GoalCallback):
        run.main(policy_type=AcquisitionPolicy,env_type=BalancedEnv,
                 run=Path('runs/ppo90_level1_balanced_goal_20261108'))
