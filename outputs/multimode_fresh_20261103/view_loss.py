"""Read-only headless replay of one lost carton using the exact 50k pair."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from rl.env import ResidualEnv
from rl.training import load_agent
from outputs.neural70_20261103 import assess

ROOT = Path(__file__).resolve().parent
RUN = Path('runs/multimode_fresh_20261103')
FRAMES = []
TIMES = {20,40,60,80,100,120,160,200,240,280,320,360,400,440}


class ViewedEnv(assess.RecordedEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.review_steps = 0
        self.viewer.config = replace(self.viewer.config, width=640, height=480,
            distance=.65, show_status=False,
            lookat=tuple(self.scene.data.xpos[self.scene.body_ids['carton']]))
        return result

    def step(self, action):
        result = super().step(action)
        self.review_steps += 1
        if self.review_steps in TIMES:
            if self.viewer.display_model is not None:
                self.viewer.camera.lookat[:] = self.scene.data.xpos[self.scene.body_ids['carton']]
            FRAMES.append((self.scene.data.time, self.viewer.frame(), result[-1]['metrics']))
        return result


def configure(checkpoint):
    torch.set_num_threads(1)
    manifest = json.loads((RUN/'manifest.json').read_text())
    config = json.loads((RUN/'configuration.json').read_text())
    reference = assess.reference
    reference.ENVIRONMENT,reference.CONTROLLER = manifest['resolved_environment'],manifest['resolved_controller']
    reference.CONFIG = config
    reference.ACTOR,reference.NORMALIZER = load_agent(checkpoint,
        lambda: ResidualEnv(reference.ENVIRONMENT,reference.CONTROLLER,config))
    reference.ResidualEnv = ViewedEnv
    return reference


def review(case, out, *, expected_success=False, save_frames=True):
    FRAMES.clear()
    assess.TRACE.clear()
    reference = assess.reference
    row,_ = reference.execute(case,reference.ACTOR.grasp_generator)
    if expected_success is not None:
        assert row['result']['success'] == expected_success, 'Replay outcome differs from evaluation'
    out.mkdir(exist_ok=True,parents=True)
    reference.write(out/'result.json',row)
    np.savez_compressed(out/'trace.npz',measurements=np.asarray(assess.TRACE))
    panel = Image.new('RGB',(1600,1280),'white')
    draw = ImageDraw.Draw(panel)
    for i,(time,rgb,metrics) in enumerate(FRAMES):
        picture = Image.fromarray(rgb)
        if save_frames:
            picture.save(out/f'frame_{i:02d}.png')
        x,y = (i%4)*400,(i//4)*320
        panel.paste(picture.resize((400,300)),(x,y))
        draw.text((x+5,y+301),f'{time:.1f}s  tilt {metrics["tilt_degrees"]:.1f}',fill='black')
    panel.save(out/'sequence.png')
    print(json.dumps(dict(seed=case['seed'],success=row['result']['success'],frames=len(FRAMES),output=str(out))),flush=True)
    return row,np.asarray(assess.TRACE)


def main():
    cases = {str(c['seed']):c for c in json.loads((ROOT/'cases.json').read_text())}
    lost = json.loads((ROOT/'comparison_50000.json').read_text())['lost']
    case = next(cases[seed] for seed in lost if cases[seed]['object_type']=='carton')
    reference = configure(RUN/'checkpoints/step_000050000')
    try:
        review(case,ROOT/'carton_review')
    finally:
        reference.NORMALIZER.close()


if __name__ == '__main__':
    main()
