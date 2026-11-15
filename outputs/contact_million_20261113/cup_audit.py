"""Read every recorded cup outcome and replay selected fixed evaluation cases."""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from controller.acquisition import contact_state
from controller.grasp_network import Generator
from rl.training import load_agent
from outputs.protected_force_20261109.contact_ablation.run import ContactMeasuredEnv
from outputs.protected_force_20261109.contact_transition_audit import frame

RUN = Path('runs/contact_observations_fresh1m_20261113')
OUT = Path(__file__).parent / 'cup_failure_audit'
CHECKPOINT = RUN / 'checkpoints/step_000250880'
SEEDS = (96086, 96037, 96002, 96012, 96059, 96019)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def inventory():
    OUT.mkdir(exist_ok=True)
    episodes = [r for r in read_rows(RUN / 'episodes.jsonl') if r['case']['object_type'] == 'cup']
    measurements = {r['case']['seed']: r['ablation_metrics']
                    for r in read_rows(RUN / 'episode_metrics.jsonl')}
    physical = {r['case']['seed']: r for r in read_rows(RUN / 'physical_episodes.jsonl')}
    rows = []
    for episode in episodes:
        case = episode['case']
        row = dict(step=episode['step'], seed=case['seed'], success=episode['success'],
                   reason=episode.get('terminal_failure_reason') or episode['status'],
                   diameter_mm=case['object_dimensions']['radius'] * 2000,
                   height_mm=case['object_dimensions']['height'] * 1000,
                   mass_kg=case['carton_mass'], friction=case['sliding_friction'])
        measured = measurements[case['seed']]
        row.update(pre_closure_tilt=measured['pre_closure_tilt']['peak_degrees'],
                   pre_pickup_tilt=measured['pre_pickup_tilt']['peak_degrees'],
                   three_pad_fraction=measured['all_three_inner_pads_loaded_fraction'],
                   relative_linear_speed=measured['mean_relative_linear_speed_m_s'],
                   relative_angular_speed=measured['mean_relative_angular_speed_rad_s'])
        release = physical[case['seed']].get('release')
        row['release_commanded'] = release is not None
        row['release_inside'] = None if release is None else release['inside']
        rows.append(row)
    with (OUT / 'all_training_cups.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT / 'training_snapshot.json').write_text(json.dumps(episodes))
    summary = dict(through_step=max(r['step'] for r in episodes), cups=len(rows),
                   successes=sum(r['success'] for r in rows),
                   failures=dict(Counter(r['reason'] for r in rows if not r['success'])))
    summary['diameter_bands'] = []
    for low, high in ((0, .9), (.9, 1), (1, 1.1), (1.1, 2)):
        selected = [r for r in rows if low <= r['diameter_mm'] / 105 < high]
        summary['diameter_bands'].append(dict(nominal_ratio=[low, high], count=len(selected),
            successes=sum(r['success'] for r in selected)))
    evaluation = []
    cases = json.loads((OUT.parent / 'settings.json').read_text())['cases']
    for directory in sorted((RUN / 'evaluations').glob('step_*')):
        for case in cases:
            path = directory / f"{case['seed']}.json"
            if case['object_type'] == 'cup' and path.exists():
                evaluation.append(dict(checkpoint=directory.name, case=case,
                                       result=json.loads(path.read_text())))
    (OUT / 'all_evaluation_cups.json').write_text(json.dumps(evaluation))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('Inventory', summary, flush=True)
    return cases


def main():
    torch.set_num_threads(1)
    cases = inventory()
    manifest = json.loads((RUN / 'manifest.json').read_text())
    config = json.loads((RUN / 'configuration.json').read_text())
    environment = manifest['resolved_environment']
    environment['viewer'].update(mode='off', width=480, height=320, show_status=False)
    saved = torch.load(CHECKPOINT / 'grasp_generator.pt', weights_only=True, map_location='cpu')
    generator = Generator(saved['config']).eval().requires_grad_(False)
    generator.load_state_dict(saved['state'])
    factory = lambda: ContactMeasuredEnv(environment, manifest['resolved_controller'], config,
                                         grasp_network=generator)
    model, normalizer = load_agent(CHECKPOINT, factory)
    try:
        for seed in SEEDS:
            path = OUT / f'{seed}.json'
            if path.exists():
                continue
            case = next(c for c in cases if c['seed'] == seed)
            env = ContactMeasuredEnv(environment, manifest['resolved_controller'], config,
                                     grasp_network=generator, case=case)
            trace, images = [], []
            moments = iter((3.25, 4., 5.5, 6.5, 9., 12.5))
            next_frame = next(moments, np.inf)
            try:
                observation, _ = env.reset(seed=seed)
                while True:
                    action, _ = model.predict(normalizer.normalize_obs(observation), deterministic=True)
                    observation, reward, done, truncated, info = env.step(action)
                    acq = env.controller.acquisition
                    feedback = env.grasp_feedback
                    contacts = contact_state(env.scene)
                    trace.append(dict(time=float(env.scene.data.time),
                        tilt=info['metrics']['tilt_degrees'], picked=env.holding_failure.picked,
                        opening=env.controller.release is not None,
                        effort_started=acq.started,
                        inner_load=np.asarray(feedback['inner_load']).tolist(),
                        alignment=np.asarray(feedback['alignment']).tolist(),
                        raw_load=[sum(c['normal_force'] for c in contacts if c['finger'] == f) for f in range(3)],
                        action=action.tolist(), finger_q=env.scene.data.qpos[env.scene.hand_q].tolist(),
                        relative_velocity=np.asarray(feedback['relative_velocity']).tolist()))
                    if env.scene.data.time >= next_frame:
                        images.append(frame(env, str(seed)))
                        next_frame = next(moments, np.inf)
                    if done or truncated:
                        images.append(frame(env, str(seed) + ' end'))
                        break
                expected = json.loads((RUN / 'evaluations/step_000250880' / f'{seed}.json').read_text())
                assert info['success'] == expected['success'] and info['status'] == expected['status']
                result = dict(case=case, checkpoint=str(CHECKPOINT),
                    success=info['success'], reason=info['status'],
                    metrics=info['ablation_metrics'], trace=trace,
                    matched_saved_evaluation=True)
                path.write_text(json.dumps(result))
                while len(images) % 2:
                    images.append(np.zeros_like(images[0]))
                grid = np.concatenate([np.concatenate(images[i:i + 2], axis=1)
                                       for i in range(0, len(images), 2)])
                cv2.imwrite(str(OUT / f'{seed}.jpg'), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
                print('Replay', seed, info['status'], 'matched saved evaluation', flush=True)
            finally:
                env.close()
    finally:
        normalizer.close()


if __name__ == '__main__':
    main()
