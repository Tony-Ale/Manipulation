"""Merged closed-loop PPO with physical holding failures ending the episode."""
import json
from pathlib import Path

import numpy as np

from environment.config import write_json
from .merged_native92 import Native92Env,Native92Policy
from . import merged50k as shared


SETTINGS=json.loads(Path(__file__).with_name('terminal_failure.json').read_text())
RUN=Path('runs/merged_terminal_failure_corrected_fresh50k_20261111')


class HoldingFailure:
    """Use actual loaded hand contact and lift, independently of phase flags."""
    def __init__(self,support_height,tolerance):
        self.support_height=support_height
        self.tolerance=tolerance
        self.picked=False
        self.lift_hand_height=None
        self.release_started=False

    def update(self,*,object_bottom,hand_height,hand_loaded,table_loaded,
               lift_phase,intended_release):
        self.picked |= bool(hand_loaded and object_bottom>self.support_height+self.tolerance)
        self.release_started |= intended_release
        if self.release_started:
            return None
        if self.picked and not hand_loaded:
            return 'object_lost'
        if lift_phase:
            if self.lift_hand_height is None:
                self.lift_hand_height=hand_height
            if (not self.picked and table_loaded and not hand_loaded and
                    hand_height>self.lift_hand_height+self.tolerance):
                return 'missed_pickup'
        return None


def holding_measurement(scene,controller,metrics):
    state=scene.observe()
    pose=state['carton']
    bottom=float(np.min(scene.geometry.vertices@pose[2,:3])+pose[2,3])
    return dict(object_bottom=bottom,hand_height=float(state['grasp'][2,3]),
        hand_loaded=any(name.startswith('right_hand_') and force>0.
                        for name,force in state['forces'].items()),
        table_loaded=state['forces'].get('table',0.)>0.,
        lift_phase=controller.acquisition.ready,
        intended_release=bool(metrics['inside'] and controller.release is not None))


class TerminalEnv(Native92Env):
    def _prepare_command(self):
        before=self.controller.release
        super()._prepare_command()
        if before is None and self.controller.release is not None and hasattr(self,'holding_failure'):
            # Capture containment at the opening transition, before physics
            # can move the released object across the container boundary.
            self.holding_failure.release_started=bool(self.scene.metrics()['inside'])

    def reset(self,**kwargs):
        observation,info=super().reset(**kwargs)
        self.failure_paid=False
        if self.plan_available:
            table=self.scene.model.geom('table').id
            height=float(self.scene.data.geom_xpos[table,2]+self.scene.model.geom_size[table,2])
            self.holding_failure=HoldingFailure(height,
                self.controller_config['ik']['position_tolerance'])
        return observation,info

    def step(self,action):
        observation,reward,terminated,truncated,info=super().step(action)
        reason=None
        if self.plan_available and not info['success']:
            reason=self.holding_failure.update(**holding_measurement(self.scene,self.controller,info['metrics']))
        if not info['success'] and (terminated or truncated or reason):
            reason=reason or ('timeout' if info['completed'] else 'execution_failure')
            if not self.failure_paid:
                terms=info['reward_terms']
                # Replace the merged recipe's existing execution-end penalty.
                reward-=terms.pop('execution_failure',0.)
                if not terminated and not truncated:
                    # The final potential becomes zero at this new boundary.
                    adjustment=-self.rl_config['reward']['shaping_scale']*self._potential*(
                        self.control_gamma**self.executed_control_steps)
                    reward+=adjustment
                    terms['shaping']+=adjustment
                    terms['effective_next_potential']=0.
                terms['terminal_failure']=-float(SETTINGS['penalty'])
                reward+=terms['terminal_failure']
                self.failure_paid=True
            self._done=True
            terminated,truncated=True,False
            info.update(success=False,is_success=False,status=reason,terminal_failure_reason=reason,
                physical_pickup=self.holding_failure.picked if self.plan_available else False)
        return observation,reward,terminated,truncated,info


def main():
    if not np.isfinite(SETTINGS['penalty']) or SETTINGS['penalty']<=0:
        raise ValueError('Terminal penalty must be finite and positive')
    setup=json.loads(Path('outputs/cup_no_carton_fresh50k_20261110/settings.json').read_text())
    shared.OUT,shared.STEPS=RUN,50176
    shared.GENERATOR=Path('outputs/cup_no_carton_fresh50k_20261110/bootstrap/grasp_generator.pt')
    shared.TEACHER=Path('outputs/cup_no_carton_fresh50k_20261110/combined_force_teacher.pt')
    shared.main(policy_class=Native92Policy,env_class=TerminalEnv,native92=True,
        setup=setup,terminal_settings=SETTINGS)


if __name__=='__main__':
    from outputs.protected_force_20261109.terminal_failure50k import main as run
    run()
