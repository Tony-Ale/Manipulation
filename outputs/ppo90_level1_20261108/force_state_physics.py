"""Matched stochastic grip check of the two fresh supervised initializations.

No PPO updates, no external PPO weights. Restore the original calibrated arm
units in both copies; this changes exploration, never nominal controller code.
"""
import json
import argparse
import torch
from outputs.neural70_20261103.assess import RecordedEnv,reference
from rl.env import ResidualEnv
from rl.training import load_agent
from .run import OUT,SOURCE


@torch.no_grad()
def restore_arm_units(model):
    native=json.loads(open('assets/models/learned_force_grasp/calibration.json').read())
    calibrated=torch.tensor(native['mean_scale'][:7],device=model.device)
    ratio=calibrated/model.policy.action_net.scale[:7]
    model.policy.log_std[:,:7].add_(ratio.log())
    model.policy.action_net.scale[:7].copy_(calibrated)
    model.force_initial_std[:7]=native['mean_scale'][:7]


def cases_for_probe(broader=False):
    cases=sorted([torch.load(p,weights_only=True)['case']
        for p in (OUT/'teacher_alignment').glob('*.pt')],key=lambda c:c['object_type'])
    if broader:
        held=set(json.loads((OUT/'offline_initials/complete/force_pretraining.json').read_text())['holdout_seeds'])
        existing={c['seed'] for c in cases}
        planned=json.loads((OUT/'aligned_teacher/plan.json').read_text())['cases']
        cases.extend(c for c in planned if c['seed'] in held and c['seed'] not in existing)
        assert len(cases)==20
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broader',action='store_true')
    parser.add_argument('--variant',choices=('both','complete','current','acquisition','acquisition_conditioned','delta_position'),default='both')
    parser.add_argument('--resample',type=int,default=0,help='Diagnostic noise refresh interval;0 retains rollout-long noise')
    parser.add_argument('--hz',type=int,choices=(20,100),default=20)
    parser.add_argument('--deterministic',action='store_true')
    parser.add_argument('--held-targets',action='store_true',help='Hold the converted servo target for each decision')
    parser.add_argument('--stop-after-failures',type=int,default=0)
    args=parser.parse_args()
    if args.resample<0:parser.error('--resample must be nonnegative')
    torch.set_num_threads(1)
    root=OUT/'force_state_physics'
    env_type=ResidualEnv
    recorded_type=RecordedEnv
    if args.held_targets:
        from .held_effort import HeldEffortEnv
        class RecordedHeldEnv(HeldEffortEnv,RecordedEnv):pass
        env_type,recorded_type=HeldEffortEnv,RecordedHeldEnv
        root=root/'held_targets'
    if args.variant=='delta_position':
        from .position_physics import RecordedPositionEnv
        from .position_grip import PositionGripEnv
        if args.held_targets:parser.error('Delta position already uses native position targets')
        env_type,recorded_type=PositionGripEnv,RecordedPositionEnv
        root=root/'delta_position'
    if args.variant.startswith('acquisition'):root=root/args.variant
    if args.deterministic or args.hz!=20:
        root=root/f"{'mean' if args.deterministic else 'stochastic'}_hz{args.hz}"
    if args.resample:root=root/f'refresh{args.resample}'
    root.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    reference.ENVIRONMENT,reference.CONTROLLER=manifest['resolved_environment'],manifest['resolved_controller']
    reference.ResidualEnv=recorded_type
    cases=cases_for_probe(args.broader)
    rows=[]
    for variant in (('complete','current') if args.variant=='both' else (args.variant,)):
        initial=OUT/'offline_initials'/variant
        reference.CONFIG=json.loads((initial/'configuration.json').read_text())
        if args.hz!=20:
            episode=reference.CONFIG['episode']
            period=episode['time_step']
            duration=period*episode['episode_length']
            episode['time_step']=1./args.hz
            episode['episode_length']=round(duration*args.hz)
            reference.CONFIG['ppo']['gamma']**=episode['time_step']/period
            assert abs(episode['time_step']*episode['episode_length']-duration)<1e-9
        model,normalizer=load_agent(initial/'checkpoints/initial',lambda:env_type(
            reference.ENVIRONMENT,reference.CONTROLLER,reference.CONFIG))
        reference.ACTOR,reference.NORMALIZER=model,normalizer
        restore_arm_units(model)
        original=model.predict
        decision=refreshes=0
        def predict(*arguments,**kwargs):
            nonlocal decision,refreshes
            if args.resample and decision and decision%args.resample==0:
                model.policy.reset_noise();refreshes+=1
            decision+=1
            return original(*arguments,**{**kwargs,'deterministic':args.deterministic})
        model.predict=predict
        try:
            for index,case in enumerate(cases):
                path=root/f"{variant}_{case['seed']}.json"
                if path.exists():result=json.loads(path.read_text())
                else:
                    torch.manual_seed(20261108+index);model.policy.reset_noise()
                    decision,refreshes=0,1
                    result,_=reference.execute(case,model.grasp_generator)
                    result['variant']=variant
                    result['stochastic']=not args.deterministic;result['ppo_updates']=0
                    result['policy_frequency_hz']=args.hz
                    result['noise_resample_steps']=args.resample or -1
                    result['noise_refreshes']=refreshes
                    result['policy_calls']=decision
                    result['held_native_targets']=args.held_targets
                    reference.write(path,result)
                rows.append(result)
                (root/'summary.json').write_text(json.dumps(rows,indent=2))
                print(variant,case['object_type'],result['result']['success'],
                      result['result']['secure_airborne_seconds'],flush=True)
                failures=sum(not r['result']['success'] for r in rows if r['variant']==variant)
                if args.stop_after_failures and failures>=args.stop_after_failures:
                    print('Stopped physical screen at failure budget',failures,flush=True)
                    break
        finally:normalizer.close()


if __name__=='__main__':main()
