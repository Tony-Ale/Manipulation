"""Side experiment: remove learned-effort restoration on unloaded flexion joints."""

from controller.acquisition import FINGERS, GraspAcquisition, contact_state


ORIGINAL_PRESSURE_COMMAND = GraspAcquisition.pressure_command


def pressure_command(self, ramp, *, preload_effort=None, contacts=None):
    """Use the causal probe's temporary reference without changing stored state.

    Install explicitly with patch.object(GraspAcquisition, 'pressure_command',
    pressure_command). The existing pressure projector, native damping, force
    adapter, and limits remain responsible for the resulting command.
    """
    if not self.learned_force:
        return ORIGINAL_PRESSURE_COMMAND(
            self, ramp, preload_effort=preload_effort, contacts=contacts)
    if contacts is None:
        contacts = self.pads.support_contacts(
            self.scene.data, contact_state(self.scene),
            self.height_tolerance, loaded_only=False)
    loaded = {c['finger'] for c in contacts if c['normal_force'] > 0.}
    reference = self.pressure_reference
    temporary_reference = reference.copy()
    q = self.scene.data.qpos[self.scene.hand_q]
    for finger, (_, joints) in enumerate(FINGERS):
        if finger not in loaded:
            temporary_reference[joints] = q[joints]
    self.pressure_reference = temporary_reference
    try:
        return ORIGINAL_PRESSURE_COMMAND(
            self, ramp, preload_effort=preload_effort, contacts=contacts)
    finally:
        self.pressure_reference = reference
