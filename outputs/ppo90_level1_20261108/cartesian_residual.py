"""Experimental robot-frame wrist corrections; unchanged native finger control.

One damped 6x6 solve per PPO decision maps translation, rotation and nullspace
corrections into native joint targets. It neither replans nor changes the
analytical baseline. Previous-action observations retain executed native units.
"""
import json
import mujoco
import numpy as np
from environment.model import ARM_NAMES
from controller.ik import InfeasibleIK,WaypointInfeasibleIK
from .absolute_hold import AbsoluteHoldEnv
from .run import OUT
from .goal_callback import GoalCallback


class CartesianArm:
    def __init__(self,scene,residual,units,damping,nullspace_joint):
        self.scene,self.native=scene,residual
        self.units=np.asarray(units,dtype=float)
        if self.units.shape!=(7,) or not np.isfinite(self.units).all() or np.any(self.units<=0) or damping<=0:
            raise ValueError('Expected positive task-space units and native IK regularization')
        self.damping=damping
        self.posture_joint=ARM_NAMES.index(nullspace_joint)
        self.half_range=(residual.upper[:7]-residual.lower[:7])/2
        self.jp,self.jr=np.zeros((3,scene.model.nv)),np.zeros((3,scene.model.nv))
        self.last={}

    def map(self,baseline,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(14,) or not np.isfinite(action).all() or np.any(np.abs(action)>1):
            raise ValueError('Expected14 finite actions in [-1,1]')
        self.last=dict(native_target_saturation=0.,linearized_task_error=0.)
        # Preserve the ordinary command exactly, including endpoint roundoff.
        if not np.any(action[:7]):return action.copy()
        scene=self.scene
        mujoco.mj_jacSite(scene.model,scene.data,self.jp,self.jr,scene.grasp_site)
        rotation=scene.pose('pelvis')[:3,:3].T
        jacobian=np.zeros((6,7))
        jacobian[:3]=rotation@self.jp[:,scene.joint_v[:7]]
        jacobian[3:6]=rotation@self.jr[:,scene.joint_v[:7]]
        task=jacobian*self.half_range[None,:]/self.units[:6,None]
        inverse=task.T@np.linalg.solve(task@task.T+self.damping*np.eye(6),np.eye(6))
        # Project a fixed native posture coordinate. Unlike an SVD vector this
        # has no arbitrary sign flips as the robot moves. Selection is calibrated
        # on private training kinematics, never object labels or task outcomes.
        posture=np.eye(7)[:,self.posture_joint]-inverse@task[:,self.posture_joint]
        delta=self.half_range*(inverse@action[:6]+posture*self.units[6]*action[6])
        lower,upper=self.native.lower[:7],self.native.upper[:7]
        centre=np.asarray(baseline)[self.native.actuators[:7]].clip(lower,upper)
        requested=centre+delta;target=requested.clip(lower,upper);delta=target-centre
        span=np.where(delta>=0,upper-centre,centre-lower)
        mapped=action.copy()
        mapped[:7]=np.divide(delta,span,out=np.zeros(7),where=span>0).clip(-1,1)
        self.last=dict(native_target_saturation=float(np.mean(requested!=target)),
                       linearized_task_error=float(np.linalg.norm(task@(delta/self.half_range)-action[:6])))
        return mapped


class CartesianGripEnv(AbsoluteHoldEnv):
    def _prepare_command(self):
        try:return super()._prepare_command()
        except WaypointInfeasibleIK as error:
            # The unchanged nominal controller has no command satisfying its
            # waypoint bound. Reuse the environment's failed-execution path;
            # never relax that bound or substitute a recovery controller.
            raise InfeasibleIK('WaypointInfeasibleIK: '+str(error)) from error

    def reset(self,**kwargs):
        result=super().reset(**kwargs)
        if self.plan_available:
            units=json.loads((OUT/'cartesian_units.json').read_text())
            self.arm_coordinates=CartesianArm(self.scene,self.residual,units['physical_units'],
                self.controller_config['ik']['damping'],units['nullspace_joint'])
        return result

    def step(self,action):
        # SB3 stores the sampled task-space action/log probability. The original
        # environment records the mapped native action as previous execution.
        mapped=self.arm_coordinates.map(self.nominal_command,action) if self.plan_available else action
        result=super().step(mapped)
        if result[2] and not result[-1]['completed'] and result[-1]['plan_available']:
            # Runtime failure must not offer a cheap escape from later grasp
            # costs. Use one existing terminal-success unit, with the same
            # intra-decision discount as the controller-tick reward.
            cost=-self.rl_config['reward']['success']*self.control_gamma**max(self.executed_control_steps-1,0)
            observation,reward,terminated,truncated,info=result
            info['reward_terms']['execution_failure']=cost
            result=(observation,reward+cost,terminated,truncated,info)
        if self.plan_available:result[-1]['arm_mapping']=self.arm_coordinates.last.copy()
        return result


class CartesianCallback(GoalCallback):
    def _on_step(self):
        for info in self.locals['infos']:
            self.logger.record_mean('reward/execution_failure',info.get('reward_terms',{}).get('execution_failure',0.))
            for key,value in info.get('arm_mapping',{}).items():
                self.logger.record_mean('control/arm_'+key,value)
        return super()._on_step()
