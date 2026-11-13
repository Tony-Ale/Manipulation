"""Read-only generator drift checks; no optimizer updates or new training data."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch

from controller.grasp_network import Generator
from environment.cases import sample_case
from outputs.mug_repair_20261103.audit_generated import audit

ROOT = Path(__file__).resolve().parent
RUN = Path('runs/mug_clean_fresh_20261103')
SNAPSHOTS = {
    'initial': RUN/'bootstrap/grasp_generator.pt',
    'step25k': RUN/'checkpoints/step_000025000/grasp_generator.pt',
    'step50k': RUN/'checkpoints/step_000050000/grasp_generator.pt',
    'final': RUN/'checkpoints/final_step_000050176/grasp_generator.pt',
}


def fit(network, samples):
    """One fixed surface variant, same targets for every saved network."""
    values = []
    with torch.no_grad():
        for start in range(0,len(samples),32):
            batch = samples[start:start+32]
            points = torch.stack([r[0][0] for r in batch])
            context,target = [torch.stack([r[i] for r in batch]) for i in (1,2)]
            features = network.condition(points,context)
            prediction = network.predict(features)
            error = (prediction-((target-network.mean)/network.scale)[:,None]).square().mean(-1)
            best = error.argmin(-1)
            selected = network.mode_probabilities(features).argmax(-1)
            raw = prediction*network.scale+network.mean
            position = (raw[torch.arange(len(batch)),selected,:3]-target[:,:3]).square().mean(-1)
            values.extend(zip(error.amin(-1).tolist(),error[torch.arange(len(batch)),selected].tolist(),
                              (best!=selected).tolist(),position.tolist()))
    a = np.asarray(values)
    return dict(examples=len(samples),best_mode_mse=float(a[:,0].mean()),
        selected_mode_mse=float(a[:,1].mean()),routing_mismatches=int(a[:,2].sum()),
        selected_position_rmse_mm=float(np.sqrt(a[:,3].mean())*1000))


def main():
    torch.set_num_threads(1)
    settings = json.loads((ROOT/'settings.json').read_text())
    rows = list(csv.DictReader((RUN/'grasp_episodes.csv').open()))
    failed = [r for r in rows if r['success']!='True']
    report = dict(training_episodes=len(rows),training_failures=len(failed),
        failure_counts={family:dict(planning=sum(r['object_type']==family and r['plan_available']=='False' for r in failed),
            execution=sum(r['object_type']==family and r['plan_available']=='True' for r in failed))
            for family in Counter(r['object_type'] for r in rows)},
        failed_cases=[dict(row,case=sample_case(settings['environment'],int(row['seed']))) for row in failed],
        limitation='Execution-failure logs do not identify slip versus failed acquisition; no original action trace was saved',
        snapshots={})
    initial = torch.load(SNAPSHOTS['initial'],weights_only=True,map_location='cpu')
    final = torch.load(SNAPSHOTS['final'],weights_only=True,map_location='cpu')
    baseline = initial['buffer']
    online = final['buffer'][initial['baseline_successes']:]
    cases = json.loads((ROOT/'cases.json').read_text())
    for name,path in SNAPSHOTS.items():
        saved = torch.load(path,weights_only=True,map_location='cpu')
        network = Generator(saved['config']).eval()
        network.load_state_dict(saved['state'])
        row = dict(epochs=saved['epochs'],online_updates=saved['online_blocks'],
                   baseline_fit=fit(network,baseline),final_online_pool_fit=fit(network,online))
        if name!='initial':
            row['heldout_geometry'] = audit(settings,cases,network)
        report['snapshots'][name] = row
        (ROOT/'generator_diagnosis.json').write_text(json.dumps(report,indent=2))
        print(name,json.dumps({k:v for k,v in row.items() if k!='heldout_geometry'}),flush=True)
        if name!='initial':print(name,row['heldout_geometry']['summary'],flush=True)


if __name__=='__main__':
    main()
