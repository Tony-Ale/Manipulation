"""Learning-only changes: trainable geometry, usable wrist units, dense stage credit."""
from rl.env import ResidualEnv
from rl.force_policy import ForcePolicy


class JointPolicy(ForcePolicy):
    def set_learning_stage(self, stage):
        # Keep all representations adaptive; retain the existing action interface.
        super().set_learning_stage('joint')
        for parameter in self.parameters():
            parameter.requires_grad_(True)


class DenseEnv(ResidualEnv):
    reward_description='Original reward plus10*stage_score/440; terminal success bonus10'
    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        terms = info['reward_terms']
        extra_terminal = 9.*terms['success']
        dense = 10.*max(info['stage_scores'].values())/self.rl_config['episode']['episode_length']
        terms['success'] += extra_terminal
        terms['dense_progress'] = dense
        return observation, reward+extra_terminal+dense, terminated, truncated, info


def wrist_units(model):
    """One-percent native-range residual units; no actuator or action bounds change."""
    model.policy.action_net.scale[:7].fill_(.01)
    model.force_initial_std[:7] = [.01]*7
    return model
