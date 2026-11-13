"""Fresh matched PPO with the clean88 generator; final canonical100 evaluation."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from unittest.mock import patch

from outputs.lr1e4_epochs2_100k_20261105 import study

ROOT=Path(__file__).resolve().parent
REFERENCE=study.ROOT
RUN=Path('runs')/ROOT.name
GENERATOR=ROOT.parent/'clearance_labels_20261105/grasp_generator.pt'
GENERATOR_EXAMPLES=88
GENERATOR_BASELINE_TARGET=None
POLICY_NAME='clean88_fresh100k'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(arm='corrected'):
    bootstrap=ROOT/'bootstrap';bootstrap.mkdir(exist_ok=True)
    for source,name in ((GENERATOR,'grasp_generator.pt'),(REFERENCE/'corrected/bootstrap/force_teacher.pt','force_teacher.pt')):
        target=bootstrap/name
        if not target.exists():copyfile(source,target)
        assert sha(target)==sha(source)
    settings=deepcopy(json.loads((REFERENCE/'corrected/settings.json').read_text()))
    config=settings['rl']
    config['experiment'].update(name=ROOT.name,run_id=ROOT.name)
    config['grasp_generator']['resume']=str(bootstrap/'grasp_generator.pt')
    if GENERATOR_BASELINE_TARGET is not None:
        config['grasp_generator']['baseline_successes']=GENERATOR_BASELINE_TARGET
        config['grasp_generator']['buffer_capacity']=max(config['grasp_generator']['buffer_capacity'],2*GENERATOR_BASELINE_TARGET)
    config['test'].update(policy=str(RUN/'checkpoints/step_000100000'),output=str(ROOT/'test100'))
    path=ROOT/'settings.json'
    if path.exists():assert json.loads(path.read_text())==settings
    path.write_text(json.dumps(settings,indent=2))
    for name in ('cases.json','force_data.json'):
        copyfile(REFERENCE/'corrected'/name,ROOT/name)
    from rl.config import validate_config
    validate_config(config)
    assert config['ppo']['learning_rate']==1e-4 and config['ppo']['n_epochs']==2
    assert config['total_timesteps']==100000
    protocol=dict(change=f'Replace frozen generator with {GENERATOR_EXAMPLES}-example generator; all PPO/controller/reward settings match corrected100k reference',
        requested_steps=100000,whole_rollout_steps=100352,seed=42,
        generator_sha256=sha(GENERATOR),generator_examples=GENERATOR_EXAMPLES,generator_frozen=True,
        ppo_resume=None,force_warmup='Same existing baseline-only supervised warmup as reference; no force-teacher data used as generator labels',
        force_stage_steps=12288,learning_rate=1e-4,n_epochs=2,
        evaluation='Only at end; exact100k snapshot, matching reference; same100 cases',
        case_file_sha256=sha(ROOT/'cases.json'),pose_fitter=False,production_changes=False)
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    return settings

def train():
    prepare()
    # Reuse the checked fresh-training path, including exact initialization audit.
    locations=lambda arm: (ROOT,RUN) if arm=='corrected' else (REFERENCE/'control',Path('runs/lr1e4_epochs2_control100k_20261105'))
    with patch.object(study,'ROOT',ROOT),patch.object(study,'locations',locations),patch.object(study,'prepare',prepare):
        study.train('corrected')

def evaluate():
    import torch
    from controller.grasp_network import Generator
    from outputs.learning_decline_20261105.approach import SafeApproachEnv
    from outputs.mug_clean_fresh_20261103 import snapshot_eval
    torch.set_num_threads(1)
    checkpoint=RUN/'checkpoints/step_000100000'
    saved=torch.load(checkpoint/'grasp_generator.pt',weights_only=True)
    original=torch.load(GENERATOR,weights_only=True)
    assert all(torch.equal(v,original['state'][k]) for k,v in saved['state'].items())
    network=Generator(saved['config']).eval();network.load_state_dict(saved['state'])
    generate=Generator.generate
    with patch.object(snapshot_eval,'ResidualEnv',SafeApproachEnv),patch.object(Generator,'generate',lambda self,p,c,n:generate(self,p,c,1)):
        snapshot_eval.evaluate(RUN,json.loads((ROOT/'cases.json').read_text()),ROOT/'test100',POLICY_NAME,network,checkpoint=checkpoint)
    bank=json.loads((ROOT/'cases.json').read_text());groups={}
    for family in ['all',*sorted({c['object_type'] for c in bank})]:
        selected=bank if family=='all' else [c for c in bank if c['object_type']==family]
        old=[json.loads((REFERENCE/f"corrected/test100_step100000/{c['seed']}.json").read_text()) for c in selected]
        new=[json.loads((ROOT/f"test100/{c['seed']}.json").read_text()) for c in selected]
        groups[family]=dict(count=len(selected),reference_successes=sum(r['success'] for r in old),
            new_successes=sum(r['success'] for r in new),planning_failures=sum(not r['plan_available'] for r in new),
            rescues=[c['seed'] for c,a,b in zip(selected,old,new) if not a['success'] and b['success']],
            losses=[c['seed'] for c,a,b in zip(selected,old,new) if a['success'] and not b['success']])
    (ROOT/'comparison.json').write_text(json.dumps(groups,indent=2))

def all_stages(*, stages=('prepare','train','evaluate'), module=None):
    environment={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    for stage in stages:
        status=dict(stage=stage,status='running')
        with (ROOT/f'{stage}.log').open('w') as stream:
            worker=subprocess.Popen([sys.executable,'-m',module or __spec__.name,stage],env=environment,stdout=stream,stderr=subprocess.STDOUT)
            status['worker_pid']=worker.pid
            (ROOT/'status.json').write_text(json.dumps(status,indent=2))
            print(stage,'started',worker.pid,flush=True)
            try:
                code=worker.wait()
            except BaseException:
                worker.terminate();worker.wait()
                raise
        if code:
            status.update(status='failed',returncode=code)
            (ROOT/'status.json').write_text(json.dumps(status,indent=2))
            raise RuntimeError(f'{stage} failed; inspect preserved log')
        print(stage,'complete',flush=True)
    (ROOT/'status.json').write_text(json.dumps(dict(status='complete')))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','train','evaluate','all'))
    args=parser.parse_args()
    {'prepare':prepare,'train':train,'evaluate':evaluate,'all':all_stages}[args.stage]()
