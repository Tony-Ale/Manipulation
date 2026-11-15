"""Paired frozen-policy inspection of the sole lost success, seed 96045."""
import argparse
from unittest.mock import patch

from controller.acquisition import GraspAcquisition, contact_state
from .. import acquisition_diagnosis as diagnosis
from .control import ORIGINAL_PRESSURE_COMMAND, pressure_command

ROOT = diagnosis.ROOT/'unloaded_effort/regression_96045'


def main(variant):
    transitions = []
    state = {}

    def measured(self, ramp, *, preload_effort=None, contacts=None):
        if contacts is None:
            contacts = self.pads.support_contacts(self.scene.data, contact_state(self.scene),
                                                  self.height_tolerance, loaded_only=False)
        loaded = tuple(any(c['finger']==finger and c['normal_force']>0 for c in contacts)
                       for finger in range(3))
        now = float(self.scene.data.time)
        lift = self.plan.demonstration.events['lift_off']['start_seconds']
        active = variant=='corrected' or (variant=='early_only' and now<lift) or (variant=='late_only' and now>=lift)
        command = (pressure_command if active else ORIGINAL_PRESSURE_COMMAND)(
            self, ramp, preload_effort=preload_effort, contacts=contacts)
        key = (loaded, active)
        if key != state.get('key'):
            state['key'] = key
            original = ORIGINAL_PRESSURE_COMMAND(self, ramp, preload_effort=preload_effort, contacts=contacts)
            transitions.append(dict(time=now, loaded=loaded, correction_active=active,
                loads=[sum(c['normal_force'] for c in contacts if c['finger']==i) for i in range(3)],
                q=self.scene.data.qpos[self.scene.hand_q].tolist(), reference=self.pressure_reference.tolist(),
                target_delta=(command-original).tolist()))
        return command

    diagnosis.OUT = ROOT/variant
    diagnosis.OUT.mkdir(parents=True, exist_ok=True)
    with patch.object(GraspAcquisition, 'pressure_command', measured):
        diagnosis.main([96045])
    if transitions:
        diagnosis.write_json(diagnosis.OUT/'contact_transitions.json', transitions)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('reference','corrected','early_only','late_only'))
    main(parser.parse_args().variant)
