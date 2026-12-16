# Build the task graphs and simulation reference

The [3D path](../reconstruction/README.md) describes how the carton moved. The [event times](../../../data/demonstration/tracking/events.json) identify when the hand took hold and let go. The task graphs connect these events to the motion and record the contacts inferred from the video.

## Build the plan

Run this command from the repository root with a new output folder. It uses the included tracking and reconstruction data.

```powershell
python -m controller.demonstration.graphs.run --output outputs/graphs --no-render
```

If you rebuilt the trajectory, append `--reconstruction outputs/reconstruction`. If you also repeated tracking, append `--tracking outputs/tracking`. The builder checks that the labels, observations, poses and timestamps agree. Omit `--no-render` to generate a visual review from the original `pilot.mp4`.

## Review the five keyframes

Each [labelled keyframe](../../../data/annotations/keyframes.json) produces one graph in `plan.json`. The four transitions between them span the grasp, lift-off, placement and release intervals.

| Frame | What the video shows |
|---:|---|
| 0 | The carton rests on the floor. |
| 177 | The hand grips the carton before lifting. |
| 252 | The hand carries the carton. |
| 357 | The carton is inside the container, still in the hand. |
| 450 | The hand has released the carton. |

Each graph links the carton, container, floor and grasp to a shared trajectory. Contact values are `true`, `false` or `null` for unknown. The plan assumes the container stays on the floor throughout.

The thumb label at frame 177 gives an approximate contact point. The robot’s [grasp search](../../grasp_search.py) chooses the finger positions. The [graph report](../../../data/demonstration/graphs/REPORT.md) explains why frame 357 records placement even though too few corners are visible to estimate a pose.

## Export the reference

```powershell
python -m controller.demonstration.export_reference --plan outputs/graphs/plan.json --output outputs/reference.json
```

The exporter uses 324 raw pose estimates and fills the 127 missing frames by interpolating position (PCHIP) and rotation (SLERP). It expresses the path relative to the container and labels the source of each pose. The [controller](../reference.py) uses the first and last graphs and tracks the centre of the carton’s bottom face across all 451 frames.

To replay this export, set `demonstration` in [controller.yaml](../../../configs/controller.yaml) and `scene_variation.fit_demonstration` in [environment.yaml](../../../configs/environment.yaml) to `outputs/reference.json`. Select `baseline`, leave comparison off and run `python -m environment.run`.
