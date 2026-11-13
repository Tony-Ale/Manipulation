"""Check desired and IK-achieved palm clearance; no rollout, filter or fallback."""
from collections import Counter
import json

import mujoco
import numpy as np
import torch

from controller.grasp_network import Generator, scene_input
from controller.grasp_contacts import GraspContacts
from controller.ik import InverseKinematics
from environment.model import HAND_NAMES, native_position_bounds
from controller.collisions import hand_obstacle_clearance
from environment.scene import Scene
from .audit_labels import clearance_probe, pose
from .collect import ROOT, write


def audit(settings, cases, network):
    rows = []
    for case in cases:
        scene = Scene(settings['environment'], case)
        points, context = scene_input(scene)
        value = network.generate(points, context, 1)[0]
        desired = scene.pose('carton') @ pose(value[:9])
        clearance = clearance_probe(scene)
        full_hand = hand_obstacle_clearance(scene)
        lower, upper = native_position_bounds(scene.model, HAND_NAMES)
        seed = scene.data.qpos.copy()
        seed[scene.hand_q] = np.clip(value[9:16], lower, upper)
        fingers = seed[scene.hand_q].copy()
        solver = InverseKinematics(scene, settings['controller']['ik'])
        q, error = solver.fit(seed, desired)
        q[scene.hand_q] = fingers
        scene.data.qpos[:] = q
        mujoco.mj_fwdPosition(scene.model, scene.data)
        cfg = settings['controller']
        probe = GraspContacts(scene,cfg['grasp']['closure_samples'],cfg['grasp']['contact_fraction_tolerance'],
            method=cfg['grasp']['method'],height_tolerance=cfg['ik']['position_tolerance'])
        quality = probe.evaluate(q,np.clip(value[16:23],lower,upper),
                                 np.clip(value[23:30],lower,upper),fingers)
        rows.append(dict(seed=case['seed'], family=case['object_type'],
            desired_palm_clearance_mm=1000*clearance(desired),
            achieved_palm_clearance_mm=1000*clearance(scene.pose('grasp')),
            desired_full_hand_clearance_mm=1000*full_hand(desired,fingers),
            achieved_full_hand_clearance_mm=1000*full_hand(scene.pose('grasp'),fingers),
            missing_contacts=quality['missing_contacts'],
            front_contacts=sum(bool(p and p['front_surface']) for p in quality['pad_contacts']),
            ik_converged=bool(error['converged'])))
    summary = {family:dict(cases=sum(r['family']==family for r in rows),
        negative_desired=sum(r['family']==family and r['desired_palm_clearance_mm']<0 for r in rows),
        negative_achieved=sum(r['family']==family and r['achieved_palm_clearance_mm']<0 for r in rows),
        negative_full_hand=sum(r['family']==family and r['achieved_full_hand_clearance_mm']<0 for r in rows),
        three_contacts=sum(r['family']==family and r['missing_contacts']==0 for r in rows),
        three_front_contacts=sum(r['family']==family and r['front_contacts']==3 for r in rows),
        unconverged_ik=sum(r['family']==family and not r['ik_converged'] for r in rows))
        for family in Counter(r['family'] for r in rows)}
    return dict(summary=summary, cases=rows,
        scope='Initialization clearance/contact-reach diagnostic only; not a runtime planning check or success test')


def main(root=ROOT):
    torch.set_num_threads(1)
    saved = torch.load(root/'bootstrap/grasp_generator.pt', map_location='cpu', weights_only=True)
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    settings = json.loads((root/'settings.json').read_text())
    cases = json.loads((root/'cases.json').read_text())
    report = audit(settings, cases, network)
    write(root/'generated_clearance.json', report)
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
