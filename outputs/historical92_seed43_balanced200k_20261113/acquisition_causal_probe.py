"""Diagnostic only: isolate unloaded-finger posture restoration, without learning."""
import json
from unittest.mock import patch

import numpy as np

from controller.acquisition import FINGERS, GraspAcquisition, contact_state
from . import acquisition_diagnosis as diagnosis


original = GraspAcquisition.pressure_command


def without_unloaded_restoration(self, ramp, *, preload_effort=None, contacts=None):
    if contacts is None:
        contacts = self.pads.support_contacts(self.scene.data, contact_state(self.scene),
                                              self.height_tolerance, loaded_only=False)
    loaded = {c['finger'] for c in contacts if c['normal_force'] > 0.}
    reference = self.pressure_reference
    diagnostic_reference = reference.copy()
    q = self.scene.data.qpos[self.scene.hand_q]
    for finger, (_, joints) in enumerate(FINGERS):
        if finger not in loaded:
            diagnostic_reference[joints] = q[joints]
    self.pressure_reference = diagnostic_reference
    try:
        return original(self, ramp, preload_effort=preload_effort, contacts=contacts)
    finally:
        self.pressure_reference = reference


if __name__ == '__main__':
    reference_directory = diagnosis.OUT
    diagnosis.OUT = diagnosis.ROOT/'acquisition_causal_probe'
    seeds = [96026, 96047, 96062, 96074, 96076, 96092, 96001, 96003, 96009]
    with patch.object(GraspAcquisition, 'pressure_command', without_unloaded_restoration):
        diagnosis.main(seeds)
    rows = []
    for seed in seeds:
        old = json.loads((reference_directory/f'{seed}.json').read_text())
        new = json.loads((diagnosis.OUT/f'{seed}.json').read_text())
        # The controller creates its pressure reference before the next PPO
        # decision switches action units. Check the actual intervention boundary.
        stop = min(next(r['time'] for r in data['ticks'] if r['reference'] is not None)
                   for data in (old, new))
        a = [r for r in old['ticks'] if r['after_time'] <= stop]
        b = [r for r in new['ticks'] if r['after_time'] <= stop]
        assert len(a) == len(b)
        error = max(float(np.max(np.abs(np.array(x[key])-y[key])))
                    for x,y in zip(a,b) for key in ('after_q','object_pose','hand_pose'))
        assert error == 0., (seed, error)
        rows.append(dict(seed=seed, identical_prefix=True, prefix_until=stop,
                         reference=old['result'], probe=new['result']))
    diagnosis.write_json(diagnosis.OUT/'comparison.json', rows)
