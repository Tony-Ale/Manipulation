"""Fresh PPO after the paired force-state diagnostic; production is unchanged."""
from pathlib import Path
from unittest.mock import patch
import rl.training as training
from . import run
from .balanced import BalancedEnv
from .force_state_policy import ForceStatePolicy
from .force_state_physics import restore_arm_units
from .structured_noise import build as structured_build
from .rehearsal import RehearsalPPO
from .goal_callback import GoalCallback


def build(*args, **kwargs):
    model, env = structured_build(*args, **kwargs)
    restore_arm_units(model)
    return model, env


if __name__ == '__main__':
    with patch.object(run, 'build', build), \
         patch.object(training, 'LoggedPPO', RehearsalPPO), \
         patch.object(run, 'Callback', GoalCallback):
        run.main(policy_type=ForceStatePolicy, env_type=BalancedEnv,
                 run=Path('runs/ppo90_level1_current_force_20261108'),
                 bootstrap=run.OUT/'aligned_bootstrap')
