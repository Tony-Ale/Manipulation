"""Six existing physical cases; integration gate, never a learning-success gate."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from environment.config import write_json
from rl.callbacks import isolated_randomness
from rl.training import load_agent
from outputs.protected_force_20261109.contact_transition_audit import frame
from .env import ContinuousImpedanceEnv

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent/'update_effect_audit/live25k'
NON_REWARD_FIELDS = {'potential', 'effective_next_potential'}


def selected_cases(directory=AUDIT):
    """Recover exact recorded scenes, never regenerate them from seed numbers."""
    selected = json.loads((directory/'selected.json').read_text())
    blocks = {}
    for item in selected:
        blocks.setdefault(item['blocks'][0], []).append(item)
    cases = {}
    for block, items in blocks.items():
        records = json.loads((directory/f'events_{block}.json').read_text())
        for item in items:
            rows = [row for row in records if row['seed'] == item['seed']]
            if not rows:
                raise ValueError(f"Missing recorded case {item['seed']}")
            case = rows[0]['case']
            if any(row['case'] != case for row in rows):
                raise ValueError('Recorded seed has inconsistent scene parameters')
            cases[item['seed']] = case
    return [(item, cases[item['seed']]) for item in selected]


def paid_reward(terms):
    return float(sum(value for name, value in terms.items() if name not in NON_REWARD_FIELDS))


def file_hashes(directory):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.iterdir() if path.is_file()}


class NativeContracts:
    """Read actual model parameters; independently reconstruct native commands."""
    def __init__(self, env):
        self.env = env
        self.scratch = mujoco.MjData(env.scene.model)
        self.count = 0
        self.maximum_command_error = self.maximum_force_error = 0.
        self.maximum_stiffness_effect = 0.
        self.saturated = np.zeros(7, int)

    def force(self, command):
        scene = self.env.scene
        mujoco.mj_copyData(self.scratch, scene.model, scene.data)
        self.scratch.ctrl[:] = command
        mujoco.mj_fwdActuation(scene.model, self.scratch)
        return self.scratch.qfrc_actuator[scene.joint_v[7:]].copy()

    def check(self, action):
        env, adapter = self.env, self.env.residual
        scene, data, model = env.scene, env.scene.data, env.scene.model
        assert np.asarray(action).shape == (17,) and np.isfinite(action).all()
        assert np.max(np.abs(action)) <= 1.
        before = {name: getattr(data, name).copy() for name in
                  ('qpos', 'qvel', 'ctrl', 'qfrc_bias', 'actuator_force')}
        time_before = data.time
        ids, joints = scene.hand_u, scene.hand_q
        gain = model.actuator_gainprm[ids, 0]
        bias = model.actuator_biasprm[ids, :3]
        q, velocity = data.qpos[joints], data.qvel[scene.joint_v[7:]]
        neutral = np.clip(env.nominal_command[ids], adapter.lower[7:], adapter.upper[7:])
        residual = action[7:14]
        target = neutral+residual*np.where(residual >= 0., adapter.upper[7:]-neutral,
                                           neutral-adapter.lower[7:])
        scales = np.exp(.5*(1.-action[14:])*np.log(adapter.minimum_stiffness))
        stiffness = scales[np.array([0, 0, 0, 1, 1, 2, 2])]
        desired = (data.qfrc_bias[scene.joint_v[7:]]-bias[:, 1]*stiffness*(target-q)
                   +bias[:, 2]*velocity)
        desired = np.clip(desired, adapter.force_lower, adapter.force_upper)
        affine = bias[:, 0]+bias[:, 1]*q+bias[:, 2]*velocity
        expected_command = np.clip((desired-affine)/gain, adapter.lower[7:], adapter.upper[7:])
        command = adapter.apply(env.nominal_command, action)
        command_error = float(np.max(np.abs(command[ids]-expected_command)))
        np.testing.assert_allclose(command[ids], expected_command, rtol=0., atol=1e-10)
        expected_force = np.clip(gain*command[ids]+affine, adapter.force_lower, adapter.force_upper)
        force = self.force(command)
        force_error = float(np.max(np.abs(force-expected_force)))
        np.testing.assert_allclose(force, expected_force, rtol=0., atol=1e-9)
        assert np.all(force >= adapter.force_lower-1e-9)
        assert np.all(force <= adapter.force_upper+1e-9)
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        assert np.all(command[ids] >= adapter.lower[7:]-1e-12)
        assert np.all(command[ids] <= adapter.upper[7:]+1e-12)
        low, high = np.asarray(action).copy(), np.asarray(action).copy()
        low[14:], high[14:] = -1., 1.
        effect = float(np.max(np.abs(self.force(adapter.apply(env.nominal_command, high))
                                   -self.force(adapter.apply(env.nominal_command, low)))))
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(data, name), value)
        assert data.time == time_before
        self.maximum_command_error = max(self.maximum_command_error, command_error)
        self.maximum_force_error = max(self.maximum_force_error, force_error)
        self.maximum_stiffness_effect = max(self.maximum_stiffness_effect, effect)
        self.saturated += np.isclose(force, adapter.force_lower, atol=1e-6) | np.isclose(force, adapter.force_upper, atol=1e-6)
        self.count += 1

    def report(self):
        return dict(endpoint_checks=self.count, maximum_command_error=self.maximum_command_error,
            maximum_native_force_error=self.maximum_force_error,
            maximum_stiffness_torque_change_nm=self.maximum_stiffness_effect,
            predicted_endpoint_force_saturation_fraction=(self.saturated/max(1, self.count)).tolist(),
            measurement='next-command diagnostics at policy endpoints, not a full physics-rate trace')


def main(output, *, pictures=True):
    from .run import inputs, check_production
    checkpoint = output/'checkpoints/initial'
    original_hashes = file_hashes(checkpoint)
    setup, generator = inputs()
    setup['environment'] = deepcopy(setup['environment'])
    setup['environment']['viewer'].update(mode='off', width=480, height=320, show_status=False)
    factory = lambda: ContinuousImpedanceEnv(setup['environment'], setup['controller'],
        setup['config'], grasp_network=generator)
    destination = output/'preflight'
    destination.mkdir(exist_ok=True)
    results = []
    cases = selected_cases()
    work = [(previous, case, 'policy') for previous, case in cases]
    work += [(previous, case, 'zero') for previous, case in cases if previous['success']]
    assert len(work) == 8
    with isolated_randomness():
        model, normalizer = load_agent(checkpoint, factory)
        try:
            for previous, case, mode in work:
                env = ContinuousImpedanceEnv(setup['environment'], setup['controller'],
                    setup['config'], case=case, grasp_network=generator)
                frames, ledger, precontact = [], [], []
                touched = False
                try:
                    observation, info = env.reset(seed=case['seed'])
                    contracts = NativeContracts(env)
                    moments = iter((3.4, 4.5, 6.5, 9.))
                    next_frame = next(moments, np.inf)
                    reward_error = 0.
                    while True:
                        assert env.observation_space.contains(observation)
                        action = np.zeros(17)
                        if mode == 'policy':
                            action, _ = model.predict(normalizer.normalize_obs(observation), deterministic=True)
                        touched |= bool(np.any(np.asarray(env.grasp_feedback['inner_load']) > 0.))
                        if not touched:
                            offset = (env.residual.equilibrium_targets(env.nominal_command, action)
                                      -env.nominal_command[env.scene.hand_u])
                            precontact.append(np.r_[action[7:14], offset])
                        contracts.check(action)
                        observation, reward, done, truncated, info = env.step(action)
                        difference = abs(float(reward)-paid_reward(info['reward_terms']))
                        reward_error = max(reward_error, difference)
                        assert difference < 1e-8, f'Reward ledger mismatch: {difference}'
                        ledger.append(dict(time=info['simulation_seconds'], reward=reward,
                            reward_terms=info['reward_terms'], inner_load=env.grasp_feedback['inner_load'].tolist(),
                            tilt_degrees=info['metrics']['tilt_degrees'],
                            physical_pickup=env.holding_failure.picked if env.plan_available else False,
                            status=info['status']))
                        if pictures and (env.scene.data.time >= next_frame or done or truncated):
                            frames.append(frame(env, f"{case['seed']} {mode}"))
                            next_frame = next(moments, np.inf)
                        if done or truncated:
                            assert env.observation_space.contains(observation)
                            break
                    before_touch = np.asarray(precontact)
                    result = dict(seed=case['seed'], mode=mode, family=case['object_type'], case=case,
                        previous_success=previous['success'], previous_reason=previous['reason'],
                        success=info['success'], status=info['status'],
                        reason=info.get('terminal_failure_reason'), decisions=len(ledger),
                        physical_outcome=info.get('physical_outcome'),
                        contact_and_tilt=info.get('ablation_metrics'),
                        precontact=dict(definition='before first loaded inner-pad contact', samples=len(precontact),
                            mean_finger_action=before_touch[:, :7].mean(0).tolist() if precontact else None,
                            maximum_absolute_finger_action=float(np.abs(before_touch[:, :7]).max()) if precontact else None,
                            mean_equilibrium_offset_radians=before_touch[:, 7:].mean(0).tolist() if precontact else None,
                            maximum_absolute_equilibrium_offset_radians=float(np.abs(before_touch[:, 7:]).max()) if precontact else None),
                        maximum_reward_ledger_error=reward_error, **contracts.report())
                    if frames:
                        if len(frames) % 2:
                            frames.append(np.zeros_like(frames[0]))
                        grid = np.concatenate([np.concatenate(frames[i:i+2], axis=1)
                                               for i in range(0, len(frames), 2)])
                        cv2.imwrite(str(destination/f"{case['seed']}_{mode}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
                    write_json(destination/f"{case['seed']}_{mode}.json", dict(result=result, ledger=ledger))
                    results.append(result)
                    write_json(destination/'progress.json', dict(completed=len(results), total=len(work), results=results))
                    print('PREFLIGHT', case['seed'], mode, case['object_type'], info['success'],
                          info['status'], 'checks', contracts.count, flush=True)
                finally:
                    env.close()
        finally:
            normalizer.close()
    assert file_hashes(checkpoint) == original_hashes, 'Preflight changed saved training state'
    assert any(row['maximum_stiffness_torque_change_nm'] > 1e-8 for row in results)
    report = dict(passed=True, purpose='Integration correctness, not proof of learned improvement',
        checkpoint=str(checkpoint), training_state_unchanged=True, production_files_unchanged=check_production(),
        cases=len(cases), episodes=len(results),
        policy_successes=sum(row['success'] for row in results if row['mode'] == 'policy'),
        zero_successes=sum(row['success'] for row in results if row['mode'] == 'zero'),
        outcomes=dict(Counter(row['status'] for row in results)), results=results)
    write_json(output/'physical_contracts.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'results'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/continuous_impedance_fresh50k_20261112'))
    parser.add_argument('--no-pictures', action='store_true')
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    main(arguments.output, pictures=not arguments.no_pictures)
