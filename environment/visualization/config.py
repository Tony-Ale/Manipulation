"""Small strict YAML configuration shared by all simulation entry points."""

from dataclasses import dataclass
import math
from pathlib import Path



@dataclass(frozen=True)
class VisualizationConfig:
    mode: str
    lookat: tuple
    distance: float
    azimuth: float
    elevation: float
    refresh_hz: float
    speed: float
    realtime: bool
    start_paused: bool
    width: int
    height: int
    fps: float
    video_name: str
    show_status: bool
    show_contacts: bool
    show_frames: bool
    hide_collision_meshes: bool

    def __post_init__(self):
        if self.mode not in ("off", "live", "record", "both"):
            raise ValueError("Visualization mode must be off, live, record or both")
        for name in ("realtime", "start_paused", "show_status", "show_contacts", "show_frames", "hide_collision_meshes"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if not isinstance(self.lookat, (list, tuple)) or len(self.lookat) != 3:
            raise ValueError("lookat must have three coordinates")
        for value in (*self.lookat, self.distance, self.azimuth, self.elevation, self.refresh_hz, self.speed, self.fps):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Camera and timing settings must be finite numbers")
        if min(self.distance, self.refresh_hz, self.speed, self.fps) <= 0:
            raise ValueError("Distance, refresh rate, speed and fps must be positive")
        for name in ("width", "height"):
            value = getattr(self, name)
            if type(value) is not int or value < 64 or value % 2:
                raise ValueError(f"{name} must be an even integer >=64")
        if (not isinstance(self.video_name, str) or Path(self.video_name).name != self.video_name
                or not self.video_name.endswith(".mp4") or "/" in self.video_name or "\\" in self.video_name):
            raise ValueError("video_name must be an MP4 filename, not a path")
        object.__setattr__(self, "lookat", tuple(self.lookat))

    @property
    def live(self):
        return self.mode in ("live", "both")

    @property
    def recording(self):
        return self.mode in ("record", "both")


