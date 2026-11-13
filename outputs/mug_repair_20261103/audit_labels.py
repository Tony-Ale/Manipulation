"""Compare teacher and neural palm clearances with the native distance oracle."""
import json

import numpy as np
import torch

from controller.grasp_network import Generator, rotation, scene_input
from environment.scene import Scene
from controller.collisions import rigid_wrist_clearance
from .collect import ROOT, write


def pose(value):
    result = np.eye(4)
    result[:3,3],result[:3,:3] = value[:3],rotation(value[3:9])
    return result


def clearance_probe(scene):
    """Native palm/table distance at a supplied wrist pose, without advancing physics."""
    return rigid_wrist_clearance(scene, (scene.model.geom('table').id,))


def main():
    torch.set_num_threads(1)
    inventory = json.loads((ROOT/'inventory.json').read_text())
    settings = json.loads((ROOT/'settings.json').read_text())
    scene = Scene(settings['environment'],inventory['examples'][0]['case'])
    home = scene.pose('grasp')
    clearance = clearance_probe(scene)
    models = {}
    for name,path in [('initial','runs/multimode_fresh_20261103/bootstrap/grasp_generator.pt'),
                      ('final','runs/multimode_fresh_20261103/checkpoints/final_step_000100352/grasp_generator.pt')]:
        saved = torch.load(path,map_location='cpu',weights_only=True)
        model = Generator(saved['config']).eval();model.load_state_dict(saved['state']);models[name]=model
    findings = []
    for item in inventory['examples']:
        with np.load(item['file']) as sample:
            points,context,target = sample['points'],sample['context'],sample['target']
        object_world = home @ np.linalg.inv(pose(context[:9]))
        row = dict(seed=item['seed'],family=item['family'],label_mm=1000*clearance(object_world @ pose(target[:9])))
        for name,model in models.items():
            prediction = model.generate(points[0],context,1)[0]
            row[name+'_mm']=1000*clearance(object_world @ pose(prediction[:9]))
        findings.append(row)
    summary = {f:{k:dict(negative=sum(x[k]<0 for x in findings if x['family']==f),
        count=sum(x['family']==f for x in findings),
        minimum_mm=min(x[k] for x in findings if x['family']==f)) for k in ('label_mm','initial_mm','final_mm')}
        for f in inventory['counts']}
    write(ROOT/'label_clearance.json',dict(summary=summary,cases=findings))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
