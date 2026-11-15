"""Frozen 100-scene paired evaluation of the unloaded-finger effort correction."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

from controller.acquisition import GraspAcquisition
from controller.grasp_network import Generator
from environment.config import write_json
import rl.env as adapter
from rl.evaluate import rollout, summarize
from rl.splits import digest, source_hashes
from rl.training import load_agent
from outputs.force_features_fresh_20261104.reward import grasp_objective
from outputs.learning_decline_20261105.approach import SafeApproachEnv
from ..acquisition_diagnosis import picture
from .control import pressure_command

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
RUN = Path('runs')/STUDY.name
CHECKPOINT = RUN/'checkpoints/postupdate_000100352'
REFERENCE = RUN/'evaluations'/CHECKPOINT.name
RESULTS = ROOT/'results'


class EvidenceEnv(SafeApproachEnv):
    """Capture a few pictures and existing feedback; no extra physics or scoring."""
    def reset(self, **kwargs):
        self.frames, self.measurements = [], []
        self.render_errors = []
        result = super().reset(**kwargs)
        self.picture_times = []
        if self.plan_available:
            events = self.controller.plan.demonstration.events
            lift = events['lift_off']['start_seconds']
            self.picture_times = [events['grasp']['start_seconds'], lift-.1, lift+.3,
                                  lift+1., 9., 12., 14., 20.]
        return result

    def step(self, action):
        observation, reward, done, truncated, info = super().step(action)
        if self.plan_available:
            state = self.scene.observe()
            self.measurements.append(dict(time=float(self.scene.data.time),
                height=float(self.scene.data.xipos[self.scene.body_ids['carton'], 2]),
                relations={k:bool(v) for k,v in state['relations'].items()}, tilt=info['metrics']['tilt_degrees'],
                inner_load=self.grasp_feedback['inner_load'].tolist()))
            if self.picture_times and self.scene.data.time >= self.picture_times[0]:
                try:
                    self.frames.append(picture(self, str(self.fixed_case['seed'])))
                    self.picture_times.pop(0)
                except (RuntimeError, ValueError) as error:
                    self.render_errors.append(str(error))
                    self.picture_times.clear()
        return observation, reward, done, truncated, info

    def save_changed_case(self, path):
        write_json(path.with_suffix('.trace.json'), self.measurements)
        if self.frames:
            frames = self.frames + [np.zeros_like(self.frames[0])]*((-len(self.frames)) % 3)
            grid = np.concatenate([np.concatenate(frames[i:i+3], axis=1)
                                   for i in range(0, len(frames), 3)])
            cv2.imwrite(str(path.with_suffix('.jpg')), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main():
    torch.set_num_threads(1)
    print('Loading frozen checkpoint and unchanged 100-scene bank.', flush=True)
    RESULTS.mkdir(exist_ok=True)
    manifest = json.loads((RUN/'manifest.json').read_text())
    environment = deepcopy(manifest['resolved_environment'])
    environment['viewer'].update(mode='off', width=400, height=300, show_status=False)
    controller = manifest['resolved_controller']
    config = json.loads((RUN/'configuration.json').read_text())
    cases = json.loads((STUDY/'cases.json').read_text())
    assert len(cases) == 100 and len({c['seed'] for c in cases}) == 100
    reference = {c['seed']:json.loads((REFERENCE/f"{c['seed']}.json").read_text()) for c in cases}
    assert sum(r['success'] for r in reference.values()) == 78
    hashes = source_hashes()
    hashes.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('configs').glob('*.yaml')})
    protocol = dict(checkpoint=str(CHECKPOINT), case_sha256=digest(cases), production_sha256=hashes,
                    artifacts={name:hashlib.sha256((CHECKPOINT/name).read_bytes()).hexdigest()
                               for name in ('policy.zip','grasp_generator.pt','normalization.pkl')},
                    correction_sha256=hashlib.sha256((ROOT/'control.py').read_bytes()).hexdigest(),
                    experiment_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                        ROOT/'evaluate.py', STUDY/'acquisition_diagnosis.py',
                        Path('outputs/force_features_fresh_20261104/reward.py'),
                        Path('outputs/force_features_fresh_20261104/policy.py'),
                        Path('outputs/learning_decline_20261105/approach.py'))},
                    settings=dict(environment=environment, controller=controller, config=config),
                    training=False, deterministic=True, reference_successes=78)
    if (ROOT/'protocol.json').exists():
        assert protocol == json.loads((ROOT/'protocol.json').read_text()), 'Experiment changed; use a new directory'
    else:
        write_json(ROOT/'protocol.json', protocol)
    saved = torch.load(CHECKPOINT/'grasp_generator.pt', weights_only=True, map_location='cpu')
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    network.requires_grad_(False)
    generate = Generator.generate
    factory = lambda case=None: EvidenceEnv(environment, controller, config, case=case, grasp_network=network)
    with patch.object(Generator, 'generate', lambda self,p,c,n:generate(self,p,c,self.proposals)), \
            patch.object(adapter, 'grasp_objective', grasp_objective), \
            patch.object(GraspAcquisition, 'pressure_command', pressure_command):
        model, normalizer = load_agent(CHECKPOINT, factory)
        weights = {k:v.clone() for k,v in model.policy.state_dict().items()}
        predict = lambda obs:model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]
        rows = []
        started, fresh = perf_counter(), 0
        try:
            for case in cases:
                path = RESULTS/f"{case['seed']}.json"
                if path.exists():
                    result = json.loads(path.read_text())
                else:
                    env = factory(case)
                    before = perf_counter()
                    info = rollout(lambda case:env, case, predict)
                    result = {key:info[key] for key in ('success','plan_available','completed',
                        'collision_seconds','status','error','error_phase','metrics','neural_proposal_rank',
                        'fallback_used','grasp_source','grasp_fallback_reason') if key in info}
                    result['render_errors'] = env.render_errors
                    result['seconds'] = perf_counter()-before
                    if bool(result['success']) != bool(reference[case['seed']]['success']):
                        env.save_changed_case(path)
                    write_json(path, result)
                    fresh += 1
                rows.append(dict(case=case, policies={'reference':reference[case['seed']], 'corrected':result}))
                rescues = [r['case']['seed'] for r in rows if not r['policies']['reference']['success']
                           and r['policies']['corrected']['success']]
                losses = [r['case']['seed'] for r in rows if r['policies']['reference']['success']
                          and not r['policies']['corrected']['success']]
                summary = dict(status='complete' if len(rows)==100 else 'running', evaluated=len(rows),
                    rescues=rescues, losses=losses, **summarize(rows))
                write_json(ROOT/'progress.json', summary)
                eta = (perf_counter()-started)/fresh*(100-len(rows))/60 if fresh else None
                print(json.dumps(dict(done=len(rows), seed=case['seed'], object=case['object_type'],
                    reference=sum(r['policies']['reference']['success'] for r in rows),
                    corrected=sum(r['policies']['corrected']['success'] for r in rows),
                    rescues=len(rescues), losses=len(losses), eta_minutes=eta)), flush=True)
            assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in weights.items())
            assert all(torch.equal(v,network.state_dict()[k]) for k,v in saved['state'].items())
            assert not normalizer.training and not normalizer.norm_reward
            current = source_hashes()
            current.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('configs').glob('*.yaml')})
            summary['verification'] = dict(policy_weights_unchanged=True, generator_weights_unchanged=True,
                production_unchanged=current==hashes, optimizer_updates=0)
            write_json(ROOT/'summary.json', summary)
        finally:
            normalizer.close()


if __name__ == '__main__':
    main()
