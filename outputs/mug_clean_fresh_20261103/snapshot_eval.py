"""Same final PPO and fixed scene bank; change only the saved neural generator."""
import argparse
import json
from pathlib import Path

import torch

from controller.grasp_network import Generator
from rl.env import ResidualEnv
from rl.evaluate import rollout, summarize
from rl.records import record_episode, record_summary
from rl.training import load_agent
from .diagnose import ROOT, RUN, SNAPSHOTS


def evaluate(run, cases, output, name, network, prepare_policy=None, *, checkpoint=None, target_successes=None):
    """One fixed bank with the existing rollout/scoring and compact resumable records."""
    if (run/'cancel_evaluation.json').exists():
        print('Evaluation cancelled by user for', run, flush=True)
        return
    output.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((run/'manifest.json').read_text())
    environment,controller = manifest['resolved_environment'],manifest['resolved_controller']
    config = json.loads((run/'configuration.json').read_text())
    factory = lambda case=None:ResidualEnv(environment,controller,config,case=case,grasp_network=network)
    model,normalizer = load_agent(checkpoint or run/'checkpoints/final_step_000050176',factory)
    if prepare_policy is not None:
        prepare_policy(model)
    predict = lambda obs:model.predict(normalizer.normalize_obs(obs),deterministic=True)[0]
    rows = []
    try:
        for index,case in enumerate(cases,1):
            path = output/f"{case['seed']}.json"
            if path.exists():
                result = json.loads(path.read_text())
            else:
                info = rollout(factory,case,predict)
                result = {key:info.get(key) for key in ('success','plan_available','completed',
                    'collision_seconds','status','error','metrics','neural_proposal_rank',
                    'fallback_used','grasp_source','grasp_fallback_reason')}
                path.write_text(json.dumps(result,indent=2))
                record_episode(output,model.num_timesteps,dict(case=case,policies={name:result}))
            rows.append(dict(case=case,policies={name:result}))
            print(name,index,len(cases),sum(r['policies'][name]['success'] for r in rows),flush=True)
            failures = sum(not r['policies'][name]['success'] for r in rows)
            if target_successes is not None and len(cases)-failures < target_successes:
                break
        summary = summarize(rows)
        if target_successes is not None:
            summary.update(status='complete' if len(rows)==len(cases) else 'stopped_unable_to_reach_target',
                expected_scenes=len(cases),observed_scenes=len(rows),target_successes=target_successes,
                maximum_possible_successes=len(cases)-failures)
        (output/'summary.json').write_text(json.dumps(summary,indent=2))
        record_summary(output,model.num_timesteps,summary)
    finally:
        normalizer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generator',choices=('initial','step50k'))
    name = parser.parse_args().generator
    saved = torch.load(SNAPSHOTS[name],weights_only=True,map_location='cpu')
    network = Generator(saved['config']).eval()
    network.load_state_dict(saved['state'])
    evaluate(RUN,json.loads((ROOT/'cases.json').read_text()),
             ROOT/'generator_comparison'/name,name,network)


if __name__=='__main__':
    main()
