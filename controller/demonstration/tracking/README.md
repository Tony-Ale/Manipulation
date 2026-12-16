# Track the pilot demonstration

Lucas–Kanade optical flow follows six marked carton corners and four points on the container rim. Reviewed labels identify occlusions, correct tracks and mark when grasp, lift and release occurred. The published run processed all 451 frames. [Tracking report](../../../data/demonstration/tracking/REPORT.md)

## Reproduce the tracks

From the project root, use the original `Humaniod project/pilot.mp4` and the [reviewed tracking labels](../../../data/annotations/tracking.json). Each command takes a fresh output directory.

| Step | Command | Result |
| --- | --- | --- |
| Inspect frames when preparing labels (optional) | `python -m controller.demonstration.tracking.review --output outputs/tracking/crops --times 0 7.5 8.5 10 13 14` | Numbered crops for checking the labels against the source video. |
| Track points | `python -m controller.demonstration.tracking.optical_flow --output outputs/tracks` | `raw_tracks.npz` with point coordinates, visibility and source timestamps, alongside the input labels and run metadata. |
| Export reviewed observations | `python -m controller.demonstration.tracking.export --run outputs/tracks --output outputs/tracking/review` | `observations.json` for pose reconstruction and `events.json` for the task plan. The review video and report show coverage and errors on reserved manual checks. |

## Editing the labels

In [tracking.json](../../../data/annotations/tracking.json), all points start at frame zero. Under `points`, enter each point's full-resolution pixel coordinates in `seed_uv_px`. Carton corners also have measured 3D coordinates in metres. The flexible container rim has only image coordinates.

Group labels from the same frame under one `frame` and `source_seconds` entry. Use `corrections` to restart lost tracks and `checks` to measure tracking error. In `invalid_intervals`, list all points hidden for the same reason from the start frame through the end frame. Their exported positions stay empty.

Rerun tracking if you change the video, crop, points, initial positions, corrections or occlusion intervals. Changes to event times or reserved checks only require a new export.

When reading the review movie, use the displayed frame ID and source timestamp to find the corresponding observation. The movie plays at a constant frame rate, while the source recording has variable timing.
