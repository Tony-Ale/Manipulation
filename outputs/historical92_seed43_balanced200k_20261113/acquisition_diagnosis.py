"""Frozen-checkpoint command/contact replays of current L-block failures and controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import rl.env as adapter
from controller.grasp_network import Generator
from environment.config import write_json
from rl.callbacks import isolated_randomness
from rl.training import load_agent
from outputs.force_features_fresh_20261104.reward import grasp_objective
from outputs.learning_decline_20261105.approach import SafeApproachEnv

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name
CHECKPOINT = RUN / 'checkpoints/postupdate_000100352'
OUT = ROOT / 'acquisition_diagnosis'


class RecordedEnv(SafeApproachEnv):
    def _advance(self, command):
        scene, acquisition = self.scene, self.controller.acquisition
        pre = dict(time=float(scene.data.time), source_time=float(self.source_time),
            action=self.previous_action.tolist(), q=scene.data.qpos[scene.hand_q].tolist(),
            nominal=self.nominal_command[scene.hand_u].tolist(), target=command[scene.hand_u].tolist(),
            predicted_effort=self.residual.effort(command).tolist(),
            reference=None if acquisition.pressure_reference is None else acquisition.pressure_reference.tolist(),
            effort=bool(self.residual.effort_active), ready=bool(acquisition.ready))
        result = super()._advance(command)
        observation = scene.observe()
        pre.update(after_time=float(scene.data.time), after_q=scene.data.qpos[scene.hand_q].tolist(),
            actual_effort=scene.data.qfrc_actuator[scene.joint_v[7:]].tolist(),
            actual_target=result[scene.hand_u].tolist(), velocity=scene.data.qvel[scene.joint_v[7:]].tolist(),
            object_com=scene.data.xipos[scene.body_ids['carton']].tolist(),
            object_pose=scene.pose('carton').tolist(), hand_pose=scene.pose('grasp').tolist(),
            floor=bool(observation['relations']['floor']), container=bool(observation['relations']['container']),
            grasp=bool(observation['relations']['grasp']))
        self.ticks.append(pre)
        return result


def picture(env, label):
    with isolated_randomness():
        env.viewer._initialize()
        env.viewer.camera.lookat[:] = env.scene.pose('carton')[:3, 3]
        env.viewer.camera.distance = .55
        image = env.viewer.frame().copy()
    cv2.putText(image, f'{label} {env.scene.data.time:.2f}s', (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
    return image


def replay(model, normalizer, network, settings, case):
    environment, controller, config = settings
    env = RecordedEnv(environment, controller, config, case=case, grasp_network=network)
    env.ticks = []
    rows, images, seen = [], [], set()
    try:
        obs, info = env.reset(seed=case['seed'])
        if not env.plan_available:
            raise RuntimeError(f"Previously planned scene {case['seed']} failed reset")
        acquisition = env.controller.acquisition
        events = env.controller.plan.demonstration.events
        lift = events['lift_off']['start_seconds']
        targets = [events['grasp']['start_seconds'], lift-.1, lift+.3, lift+1., 9., 12.]
        while True:
            action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
            row = dict(time=float(env.scene.data.time), state=obs['state'].tolist(), action=action.tolist(),
                before={k:np.asarray(env.grasp_feedback[k]).tolist() for k in
                        ('inner_load','contacts','geometry_error','relative_velocity','alignment')})
            obs, reward, done, truncated, info = env.step(action)
            row.update(after_time=float(env.scene.data.time), reward=float(reward),
                reward_terms=info['reward_terms'],
                after={k:np.asarray(env.grasp_feedback[k]).tolist() for k in
                       ('inner_load','contacts','geometry_error','relative_velocity','alignment')})
            rows.append(row)
            for i, time in enumerate(targets):
                if i not in seen and env.scene.data.time >= time:
                    images.append(picture(env, f"{case['seed']} {'close' if i == 0 else 'lift/hold'}"))
                    seen.add(i)
            if done or truncated:
                break
        ticks = env.ticks
        height = np.array([r['object_com'][2] for r in ticks])
        airborne = [r for r in ticks if not r['floor'] and not r['container'] and r['grasp']]
        three = [r for r in rows if min(r['after']['inner_load']) > 0.]
        effort = next(r for r in ticks if r['effort'])
        expected = json.loads((RUN/'evaluations'/CHECKPOINT.name/f"{case['seed']}.json").read_text())
        result = dict(seed=case['seed'], success=info['success'], expected_success=expected['success'],
            matched_success=bool(info['success']) == bool(expected['success']),
            selected_mode=info.get('neural_proposal_rank'), events=events,
            first_effort_time=effort['time'], first_airborne_contact_time=airborne[0]['after_time'] if airborne else None,
            airborne_contact_seconds=len(airborne)*env.dt,
            max_com_rise_m=float(height.max()-height[0]),
            first_three_pad_time=three[0]['after_time'] if three else None,
            three_pad_seconds=len(three)*env.policy_dt, final_metrics=info['metrics'],
            native_friction=env.scene.model.dof_frictionloss[env.scene.joint_v[7:]].tolist(),
            native_force_lower=env.residual.force_lower.tolist(), native_force_upper=env.residual.force_upper.tolist(),
            opening=acquisition.opening.tolist(), touch=acquisition.touch.tolist(), closing=acquisition.closing.tolist())
        write_json(OUT/f"{case['seed']}.json", dict(result=result, case=case, decisions=rows, ticks=ticks))
        grid = np.concatenate([np.concatenate(images[i:i+3], axis=1) for i in (0,3)])
        cv2.imwrite(str(OUT/f"{case['seed']}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(json.dumps(result), flush=True)
    finally:
        env.close()


def main(seeds):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((RUN/'manifest.json').read_text())
    environment = deepcopy(manifest['resolved_environment'])
    environment['viewer'].update(mode='off', width=400, height=300, show_status=False)
    settings = environment, manifest['resolved_controller'], json.loads((RUN/'configuration.json').read_text())
    cases = json.loads((ROOT/'cases.json').read_text())
    if not seeds:
        seeds = [c['seed'] for c in cases if c['object_type']=='l_block' and not json.loads(
            (RUN/'evaluations'/CHECKPOINT.name/f"{c['seed']}.json").read_text())['success']]
        seeds += [96001,96003,96009]
    saved = torch.load(CHECKPOINT/'grasp_generator.pt', weights_only=True)
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    generate = Generator.generate
    with patch.object(Generator, 'generate', lambda self,p,c,n:generate(self,p,c,self.proposals)), \
            patch.object(adapter, 'grasp_objective', grasp_objective):
        model, normalizer = load_agent(CHECKPOINT, lambda: SafeApproachEnv(*settings, grasp_network=network))
        weights = {k:v.clone() for k,v in model.policy.state_dict().items()}
        try:
            for seed in seeds:
                if (OUT/f'{seed}.json').exists():
                    continue
                case = next(c for c in cases if c['seed']==seed)
                replay(model, normalizer, network, settings, case)
            assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in weights.items())
            write_json(OUT/'verification.json', dict(seeds=seeds, optimizer_updates=0,
                policy_weights_unchanged=True, checkpoint=str(CHECKPOINT),
                measurement='Controller-tick physical states and decision-rate contact/reward feedback'))
        finally:
            normalizer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='*')
    main(parser.parse_args().seeds)
