"""Shared display contracts: strict settings, isolated state and interruptible ticks."""

from contextlib import contextmanager, nullcontext
import json
import threading

import cv2
import mujoco
import numpy as np
import pytest

from environment.visualization import VisualizationConfig, Visualizer, ViewerClosed
from environment.config import load_yaml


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


@pytest.mark.parametrize("settings", [
    {"mode": False}, {"speed": 0}, {"fps": float("nan")}, {"width": 65},
    {"height": True}, {"lookat": [1, 2]}, {"realtime": "yes"},
    {"video_name": "../other.mp4"}, {"video_name": "a\\b.mp4"},
])
def test_invalid_config(settings):
    with pytest.raises(ValueError):
        visual_config(**settings)


def test_off_is_lazy_and_display_copy_is_isolated():
    model, data = scene()
    with Visualizer(model, data, visual_config()) as visual:
        visual.before_step()
        visual.update()
        assert visual.display_model is None
        visual._initialize()
        visual.display_data.qpos[:] = 42
        visual.display_model.opt.gravity[:] = 0
        assert data.qpos[0] == 0
        assert model.opt.gravity[2] == -9.81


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
    visual.close()  # Cleanup is safe to call twice.
    capture = cv2.VideoCapture(str(tmp_path / "execution.mp4"))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == visual.frames == 6
        assert capture.read()[0]
    finally:
        capture.release()
    metadata = (tmp_path / "visualization.json").read_bytes()
    with pytest.raises(FileExistsError):
        with Visualizer(model, data, config, tmp_path) as duplicate:
            duplicate.update()
    assert (tmp_path / "visualization.json").read_bytes() == metadata
    assert json.loads(metadata)["display_isolated_from_physics"]


class FakeViewer:
    def __init__(self):
        self.cam, self.opt = mujoco.MjvCamera(), mujoco.MjvOption()
        self.user_scn = mujoco.MjvScene()
        self.running = True
        self.refreshed = threading.Event()

    def lock(self):
        return nullcontext()

    def is_running(self):
        return self.running

    def sync(self, **kwargs):
        self.refreshed.set()

    def set_texts(self, texts):
        self.texts = texts

    def close(self):
        self.running = False


def test_pause_single_tick_resume_and_window_close(monkeypatch):
    import mujoco.viewer
    viewer = FakeViewer()
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *a, **k: viewer)
    model, data = scene()
    with Visualizer(model, data, visual_config(mode="live", start_paused=True,
                                                     realtime=False)) as visual:
        completed = threading.Event()
        worker = threading.Thread(target=lambda: (visual.before_step(), completed.set()), daemon=True)
        worker.start()
        try:
            assert viewer.refreshed.wait(3)
            assert not completed.wait(.03)
            assert data.time == 0
            visual._key(ord("N"))
            assert completed.wait(3)
            assert visual.paused and visual._steps == 0
            visual._key(ord("P"))
            visual.before_step()
            viewer.close()
            with pytest.raises(ViewerClosed):
                visual.before_step()
        finally:
            if visual.paused:
                visual._key(ord("P"))
            worker.join(3)


def test_slow_refresh_still_leaves_a_controller_interval(monkeypatch):
    import mujoco.viewer
    import environment.visualization.session as session
    viewer = FakeViewer()
    clock = [0.]
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *a, **k: viewer)
    monkeypatch.setattr(session.time, "perf_counter", lambda: clock[0])
    def slow_sync(**kwargs):
        clock[0] += .2  # Longer than the configured 1/30 s refresh interval.
    viewer.sync = slow_sync
    model, data = scene()
    with Visualizer(model, data, visual_config(mode="live", realtime=False)) as visual:
        visual.before_step()
        assert clock[0] == .2
        visual.before_step()
        assert clock[0] == .2  # No immediate second expensive synchronization.


def test_live_sync_copies_only_integration_state_and_cannot_change_physics(monkeypatch):
    import mujoco.viewer
    viewer = FakeViewer()
    received = {}
    locked = [False]
    @contextmanager
    def lock():
        locked[0] = True
        try:
            yield
        finally:
            locked[0] = False
    viewer.lock = lock
    def launch(model, data, **kwargs):
        received.update(model=model, data=data)
        viewer.user_scn = mujoco.MjvScene(model, maxgeom=10)
        return viewer
    monkeypatch.setattr(mujoco.viewer, 'launch_passive', launch)
    model, data = scene()
    reference = mujoco.MjData(model)
    mujoco.mj_copyData(reference, model, data)
    displayed = mujoco.MjData(model)
    def sync(*, state_only=False):
        assert state_only
        assert locked[0]  # Copy and publish without yielding to the render thread.
        display = received['data']
        np.testing.assert_array_equal(display.qpos, data.qpos)
        np.testing.assert_array_equal(display.qvel, data.qvel)
        np.testing.assert_array_equal(display.ctrl, data.ctrl)
        # Reproduce the viewer's forward pass on its private display copy.
        mujoco.mj_copyState(model, data, displayed, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model, displayed)
        mujoco.mj_forward(received['model'], display)
        np.testing.assert_array_equal(display.xpos, displayed.xpos)
        display.qpos[:] = 42
        display.ctrl[:] = 42
        received['model'].opt.gravity[:] = 0
    viewer.sync = sync
    with Visualizer(model, data, visual_config(mode='live', realtime=False)) as visual:
        visual._initialize()
        assert not viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW]
        assert not viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]
        monkeypatch.setattr(mujoco, 'mj_copyData',
                            lambda *a: pytest.fail('Copied unused physics workspace during live refresh'))
        for _ in range(20):
            mujoco.mj_step(model, data)
            mujoco.mj_step(model, reference)
            visual._refresh(force=True)
            np.testing.assert_array_equal(data.qpos, reference.qpos)
            np.testing.assert_array_equal(data.qvel, reference.qvel)
            np.testing.assert_array_equal(model.opt.gravity, [0, 0, -9.81])


def test_status_overlay_does_not_block_each_scene_refresh(monkeypatch):
    import mujoco.viewer
    import environment.visualization.session as session
    viewer = FakeViewer()
    clock, overlays, frames = [0.], [], []
    monkeypatch.setattr(mujoco.viewer, 'launch_passive', lambda *a, **k: viewer)
    monkeypatch.setattr(session.time, 'perf_counter', lambda: clock[0])
    viewer.set_texts = lambda texts: overlays.append(texts)
    viewer.sync = lambda **kw: frames.append(clock[0])
    model, data = scene()
    with Visualizer(model, data, visual_config(mode='live', realtime=False,
                                             show_status=True)) as visual:
        visual.before_step()
        for instant in (.04, .08, .12, .16):
            clock[0] = instant
            visual.before_step()
        assert len(frames) == 5  # Scene refreshes retain their configured rate.
        assert len(overlays) == 1
        clock[0] = .21
        visual.before_step()
        assert len(overlays) == 2
        visual._key(ord('P'))
        clock[0] = .25
        visual._refresh()
        assert 'PAUSED' in overlays[-1][2]  # State changes are shown immediately.
