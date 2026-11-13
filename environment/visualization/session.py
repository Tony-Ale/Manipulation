"""Live viewing and recording of display copies, never the controller's live state."""

from copy import copy
from dataclasses import asdict
import json
from pathlib import Path
import threading
import time

import cv2
import mujoco

from .config import VisualizationConfig


class ViewerClosed(RuntimeError):
    """User interruption, not a successful episode or an RL failure sample."""


class Visualizer:
    def __init__(self, model, data, config, output=None):
        self.model, self.data = model, data
        self.config = config
        self.output = None if output is None else Path(output)
        if self.config.recording and self.output is None:
            raise ValueError("Recording requires an output directory")
        self.viewer = self.renderer = self.writer = None
        self.display_model = self.display_data = None
        self.closed = False
        self.paused = self.config.start_paused
        self._steps = 0
        self._keys = threading.Lock()
        self._next_frame = float(data.time)
        self._last_refresh = float("-inf")
        self._last_text = float("-inf")
        self._wall_origin = None
        self._sim_origin = float(data.time)
        self.frames = 0
        self.status = {}
        self._started = False

    def _key(self, key):
        with self._keys:
            if key == ord("P"):
                self.paused = not self.paused
                self._steps = 0
                self._wall_origin = None
            elif key == ord("N"):
                self.paused = True
                self._steps += 1
            self._last_text = float("-inf")

    def _initialize(self):
        if self.closed:
            raise RuntimeError("Visualizer is closed")
        if self.display_model is not None:
            return
        if self.config.recording and (self.output / self.config.video_name).exists():
            raise FileExistsError(f"Recording already exists: {self.output / self.config.video_name}")
        # Viewer controls/perturbations affect ONLY this copy. No live model/data
        # is ever passed to GLFW, and nothing is copied back into the controller.
        self.display_model = copy(self.model)
        self.display_model.vis.global_.offwidth = max(self.config.width, self.display_model.vis.global_.offwidth)
        self.display_model.vis.global_.offheight = max(self.config.height, self.display_model.vis.global_.offheight)
        self.display_data = mujoco.MjData(self.display_model)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = self.config.lookat
        self.camera.distance, self.camera.azimuth, self.camera.elevation = (
            self.config.distance, self.config.azimuth, self.config.elevation)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = not self.config.hide_collision_meshes
        self.options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = self.config.show_contacts
        self.options.frame = mujoco.mjtFrame.mjFRAME_BODY if self.config.show_frames else mujoco.mjtFrame.mjFRAME_NONE
        self._copy_state()
        try:
            if self.config.live:
                from mujoco.viewer import launch_passive
                self.viewer = launch_passive(self.display_model, self.display_data,
                                             key_callback=self._key, show_left_ui=False, show_right_ui=False)
                with self.viewer.lock():
                    self.viewer.cam.lookat[:] = self.camera.lookat
                    self.viewer.cam.distance = self.camera.distance
                    self.viewer.cam.azimuth = self.camera.azimuth
                    self.viewer.cam.elevation = self.camera.elevation
                    self.viewer.opt.geomgroup[:] = self.options.geomgroup
                    self.viewer.opt.flags[:] = self.options.flags
                    self.viewer.opt.frame = self.options.frame
                    # Decorative extra render passes compete with live control.
                    self.viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    self.viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            if self.config.recording:
                self.output.mkdir(parents=True, exist_ok=True)
                path = self.output / self.config.video_name
                if path.exists():
                    raise FileExistsError(f"Recording already exists: {path}")
                self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.config.fps, (self.config.width, self.config.height))
                if not self.writer.isOpened():
                    raise RuntimeError("Could not open video encoder")
            self._started = True
        except Exception:
            self.close()
            raise

    def _copy_state(self):
        mujoco.mj_copyData(self.display_data, self.display_model, self.data)

    def _text(self):
        details = " | ".join(f"{key}: {value}" for key, value in self.status.items())
        return f"{self.data.time:.2f}s | {details}", "PAUSED" if self.paused else "RUNNING"

    def _refresh(self, force=False):
        if not self.viewer.is_running():
            raise ViewerClosed("Viewer closed before execution completed")
        now = time.perf_counter()
        if not force and now-self._last_refresh < 1/self.config.refresh_hz:
            return
        # MuJoCo's overlay setter waits for the previous text to be displayed.
        # Refresh readable status at 5 Hz without throttling scene updates.
        if self.config.show_status and (force or now-self._last_text >= .2):
            text, state = self._text()
            self.viewer.set_texts((None, None, f"{state} | P: pause/resume | N: one tick", text))
            self._last_text = time.perf_counter()
        with self.viewer.lock():
            # The live viewer needs integration state, not copied solver workspaces
            # or repeated model transfers. It reconstructs its own display data.
            mujoco.mj_copyState(self.model, self.data, self.display_data,
                                mujoco.mjtState.mjSTATE_INTEGRATION)
            self.viewer.sync(state_only=True)
        # Start the interval after synchronization. On a slow renderer, measuring
        # from its start would make every controller tick request another refresh.
        self._last_refresh = time.perf_counter()

    def before_step(self):
        """Call BEFORE each controller tick. Pausing never advances simulation time."""
        if not self.config.live:
            return
        self._initialize()
        while True:
            self._refresh()
            with self._keys:
                paused = self.paused
                if paused and self._steps:
                    self._steps -= 1
                    return
            if paused:
                time.sleep(min(.01, 1/self.config.refresh_hz))
                continue
            now = time.perf_counter()
            if self._wall_origin is None:
                self._wall_origin, self._sim_origin = now, float(self.data.time)
            deadline = self._wall_origin+(self.data.time-self._sim_origin)/self.config.speed
            if not self.config.realtime or now >= deadline:
                return
            # Short sleeps keep closing/pause responsive at slow playback speeds.
            time.sleep(min(.01, deadline-now))

    def frame(self, status=None):
        """Return an RGB image on demand, including in headless rgb_array mode."""
        self._initialize()
        if status is not None:
            self.status = status
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.display_model, height=self.config.height, width=self.config.width)
        if self.viewer is not None:
            with self.viewer.lock():
                self._copy_state()
                self.renderer.update_scene(self.display_data, self.camera, scene_option=self.options)
        else:
            self._copy_state()
            self.renderer.update_scene(self.display_data, self.camera, scene_option=self.options)
        rgb = self.renderer.render().copy()
        if self.config.show_status:
            text, _ = self._text()
            cv2.rectangle(rgb, (0, 0), (self.config.width, 38), (20, 20, 20), -1)
            cv2.putText(rgb, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1, cv2.LINE_AA)
        return rgb

    def update(self, status=None):
        """Call after a completed tick; recording follows simulation time only."""
        if self.config.mode == "off":
            return
        self._initialize()
        self.status = status or {}
        if self.config.live:
            self._refresh()
        if self.config.recording and self.data.time+1e-10 >= self._next_frame:
            rgb = self.frame()
            while self.data.time+1e-10 >= self._next_frame:
                self.writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                self.frames += 1
                self._next_frame += 1/self.config.fps

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.writer is not None:
                self.writer.release()
        finally:
            try:
                if self.renderer is not None:
                    self.renderer.close()
            finally:
                if self.viewer is not None:
                    self.viewer.close()
        if self._started and self.output is not None and self.config.mode != "off":
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "visualization.json").write_text(json.dumps({
                "settings": asdict(self.config), "recorded_frames": self.frames,
                "display_isolated_from_physics": True}, indent=2), encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
