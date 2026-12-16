"""Recording a replay must preserve the physics trajectory."""

import cv2
import mujoco
import numpy as np

from environment.config import load_yaml
from environment.visualization import VisualizationConfig, Visualizer


def visual_config(**changes):
    return VisualizationConfig(**{**load_yaml("configs/environment.yaml")["viewer"], "mode": "off", **changes})


def scene():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <light pos="0 0 3"/><geom type="plane" size="2 2 .1"/>
      <body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_real_recording_has_exact_physics_parity(tmp_path):
    model, data = scene()
    reference = mujoco.MjData(model)
    mujoco.mj_copyData(reference, model, data)
    config = visual_config(mode="record", width=160, height=120, fps=25,
                                 lookat=(0, 0, .5), distance=3)
    with Visualizer(model, data, config, tmp_path) as visual:
        for _ in range(100):
            visual.before_step()
            mujoco.mj_step(model, data)
            mujoco.mj_step(model, reference)
            visual.update({"phase": "test"})
            np.testing.assert_array_equal(data.qpos, reference.qpos)
            np.testing.assert_array_equal(data.qvel, reference.qvel)
        rgb = visual.frame()
        assert rgb.shape == (120, 160, 3)
    capture = cv2.VideoCapture(str(tmp_path / "execution.mp4"))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == visual.frames == 6
        assert capture.read()[0]
    finally:
        capture.release()
