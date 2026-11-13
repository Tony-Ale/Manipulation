"""Route the existing pre-closure disturbance cost to the single task reward.

No action, observation, controller, timing, success, or holding-reward change.
GraspHoldEnv already samples this cost at controller rate and stops at grasp
start. The wrapper consumes that recorded negative term exactly once.
"""
import math

from outputs.protected_force_20261109.ik_continuity.train200k import TrainingEnv


def pay_approach_disturbance(reward, info):
    """Return a new task ledger without mutating the parent's local objective."""
    terms = info['reward_terms']
    if 'approach_disturbance' in terms:
        raise ValueError('Approach disturbance is already present in the task reward ledger')
    cost = float(info.get('grasp_hold', {}).get('terms', {}).get('approach_disturbance', 0.))
    if not math.isfinite(cost) or cost > 0.:
        raise ValueError('Expected the existing finite non-positive approach disturbance term')
    return reward + cost, {**info, 'reward_terms': {**terms, 'approach_disturbance': cost}}


class ApproachEnv(TrainingEnv):
    """The existing environment, with its existing approach cost paid once."""

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        reward, info = pay_approach_disturbance(reward, info)
        return observation, reward, terminated, truncated, info


def validate_replay():
    """Replay one authorized saved cup prefix; print a report, never train/save.

    Only the saved generator and recorded actions are used. There is no actor,
    optimizer, extra physics step, or policy inference in this bounded check.
    """
    from copy import deepcopy
    import json
    from pathlib import Path
    import time

    import numpy as np
    import torch

    from controller.grasp_network import Generator

    torch.set_num_threads(1)
    directory = Path(__file__).resolve().parents[1]
    bank_path = directory/'contact_mechanics/bank/96075_late.json'
    bank = json.loads(bank_path.read_text())
    source = json.loads(Path(bank['source']).read_text())
    run = Path(bank['run'])
    manifest = json.loads((run/'manifest.json').read_text())
    configuration = json.loads((run/'configuration.json').read_text())
    settings = deepcopy(manifest['resolved_environment'])
    settings['viewer']['mode'] = 'off'
    saved = torch.load(run/'checkpoints/initial/grasp_generator.pt', weights_only=True)
    generator = Generator(saved['config']).eval().requires_grad_(False)
    generator.load_state_dict(saved['state'])
    weights = {key: value.clone() for key, value in generator.state_dict().items()}
    env = ApproachEnv(settings, manifest['resolved_controller'], configuration,
        case=bank['case'], grasp_network=generator)
    started = time.perf_counter()
    costs, paid = [], []
    try:
        observation, _ = env.reset(seed=bank['seed'])
        for index, original in enumerate(bank['trace']):
            np.testing.assert_array_equal(observation['state'], source['trace'][index]['state'])
            action = np.clip(original['action'], -1., 1.)
            observation, reward, done, truncated, info = env.step(action)
            np.testing.assert_array_equal(env.scene.pose('carton'), original['object_pose'])
            np.testing.assert_array_equal(env.scene.pose('grasp'), original['hand_pose'])
            np.testing.assert_array_equal(env.scene.data.qpos[env.scene.hand_q], original['finger_q'])
            np.testing.assert_array_equal(env.grasp_feedback['inner_load'], original['feedback']['inner_load'])
            cost = original['grasp_hold']['terms'].get('approach_disturbance', 0.)
            assert info['grasp_hold'] == original['grasp_hold']
            assert reward == original['reward'] + cost
            assert info['reward_terms'] == {**original['terms'], 'approach_disturbance': cost}
            assert info['metrics'] == original['metrics']
            assert (done, truncated) == (original['terminated'], original['truncated'])
            costs.append(cost)
            paid.append(reward)
        assert done or truncated
        assert info['success'] == bank['success']
        assert info.get('terminal_failure_reason') == bank['reason']
        assert all(torch.equal(value, generator.state_dict()[key]) for key, value in weights.items())
        gamma = configuration['ppo']['gamma']
        # A policy interval straddling grasp start may contain earlier paid ticks.
        after_start = [index for index, row in enumerate(source['trace'])
            if row['before']['source_time'] >= bank['grasp_start']]
        assert all(costs[index] == 0. for index in after_start)
        return dict(seed=bank['seed'], decisions=len(paid),
            saved_states_actions_physics_metrics_and_outcome_preserved=True,
            task_reward_equals_old_plus_recorded_approach_cost=True,
            other_reward_terms_and_local_ledger_preserved=True,
            post_grasp_start_intervals_have_zero_approach_cost=True,
            nonzero_cost_decisions=sum(cost != 0. for cost in costs),
            approach_cost_sum=sum(costs),
            discounted_approach_cost=sum(gamma**index*cost for index, cost in enumerate(costs)),
            final_success=bool(info['success']), reason=info.get('terminal_failure_reason'),
            frozen_generator=True, policy_loaded=False, optimizer_steps=0,
            wall_seconds=time.perf_counter()-started)
    finally:
        env.close()


if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-replay', action='store_true')
    args = parser.parse_args()
    if not args.validate_replay:
        parser.error('Only the bounded --validate-replay check is supported')
    print(json.dumps(validate_replay(), indent=2))
