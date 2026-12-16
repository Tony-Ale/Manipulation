# Replay and record a scene

Set `viewer.mode` in [configs/environment.yaml](../../configs/environment.yaml), then run `python -m environment.run` from the repository root. The [replay guide](../../README.md#replay-a-controller) explains how to choose a controller and seed.

| Mode | What happens |
|---|---|
| `live` | Watch the simulation in a window. |
| `record` | Save a video without opening a window. |
| `both` | Watch and record the same scene. |
| `"off"` | Run without a window or recording. |

Press **P** to pause or resume. Press **N** to advance one controller tick and pause. Use the mouse to orbit, pan or zoom. Camera controls affect only the display. Closing the window interrupts the episode.

Recordings follow simulation time. The viewer saves `execution.mp4` and `visualization.json` in a timestamped folder under `outputs/baseline/`, with a subfolder for each controller. Change `output` to choose the root folder and `viewer.video_name` to rename the video.
