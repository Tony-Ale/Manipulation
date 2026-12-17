# Recover the carton’s 3D path

The solver estimates the carton’s position and orientation from its measured dimensions, the camera model and at least four visible corners. These estimates give the baseline a path to adapt in simulation.

## Rebuild from the included data

Run this command from the repository root to create `outputs/reconstruction`, the folder the [graph builder](../graphs/README.md) reads by default. Choose a new folder for each run. The `--no-render` option lets you use the saved measurements without the original video.

```powershell
python -m controller.demonstration.reconstruction.run --output outputs/reconstruction --no-render
```

| Input | How the solver uses it |
|---|---|
| [Camera fit](../../../data/demonstration/calibration/camera.json) | Projects 3D corners onto the image. |
| [Tracking labels](../../../data/annotations/tracking.json) and [observations](../../../data/demonstration/tracking/observations.json) | Match each visible carton corner to its image position and timestamp. |
| [Container labels](../../../data/annotations/container.json) | Use four rim points and the measured opening to estimate the container’s position and orientation. |

If you repeated [camera calibration](../calibration/README.md) and [tracking](../tracking/README.md), append `--camera outputs/calibration/camera.json --observations outputs/tracking/observations.json`. Use `--annotations` for custom tracking labels and `--reference` for custom container labels. All inputs must identify the same source video.

## Read the result

The [pose solver](pose.py) uses [OpenCV’s perspective-n-point methods](https://docs.opencv.org/4.12.0/d5/d1f/calib3d_solvePnP.html). It checks how closely projected corners match the tracks, rejects ambiguous poses and screens sudden jumps between consecutive frames. It smooths each continuous segment separately.

In the pilot recording, **324 of 451 frames** had enough visible corners for a pose estimate. The remaining 127 stay empty until [reference export](../graphs/README.md).

- `trajectory.json` stores a timestamp and a carton pose (`T_camera_carton`) for each frame. A `null` pose marks a gap. The container stays fixed, so the file stores its transform once. Multiply `T_container_camera` by `T_camera_carton` to express a pose relative to the container.
- `inputs.json` records the source hashes, OpenCV version and reconstruction thresholds. Keep it with `trajectory.json` and use the same source files to build the task graphs.
- `pose_checks.json` records camera sensitivity, smoothed poses, rejected candidates and projection errors against reserved labels. `support_checks.json` compares the carton’s lowest corner with the estimated floor height.

Translations use metres. The carton origin is corner A on the top face. The container origin lies on the inside floor below the back rim corner. Treat depth as approximate given the [camera calibration results](../calibration/README.md#repeat-the-camera-fit).

With the original `pilot.mp4`, omit `--no-render` to inspect the raw pose overlays in `reprojection.mp4` and the path in `trajectory_3d.png`.

Next, [build the task graphs](../graphs/README.md).
