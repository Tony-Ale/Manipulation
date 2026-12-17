# Track the carton and container

Lucas–Kanade optical flow follows six carton corners and four points on the container rim. Manual labels mark when a point disappears, where it reappears and when the hand grasps or releases the carton.

The [saved observations](../../../data/demonstration/tracking/observations.json) are ready for [3D reconstruction](../reconstruction/README.md). The [task graphs](../graphs/README.md) use the frame timestamps to turn the [event labels](../../../data/annotations/tracking.json) into time intervals.

## Repeat the tracking

Use the original `Humaniod project/pilot.mp4`. The tracker checks the recording against the hash in [tracking.json](../../../data/annotations/tracking.json). Run both commands from the repository root with new output folders.

```powershell
python -m controller.demonstration.tracking.optical_flow --output outputs/tracks
python -m controller.demonstration.tracking.export --run outputs/tracks --output outputs/tracking
```

The raw tracks in `raw_tracks.npz` and the review video in `tracking_review.mp4` cover both the carton and the rim. The generated `outputs/tracking/REPORT.md` shows how often each point stayed visible and when each event occurred.

In `observations.json`, the frame number is the zero-based index in `frames`. Every frame has a `timestamp_seconds` value. The `point_ids` list contains only carton corners. Frames with at least four usable corners include their original image coordinates in `uv_px`, in the same order as `point_ids`. A `null` marks a lost or excluded corner. Other frames contain only the timestamp.

## Review or edit the labels

For a closer look at selected times, extract numbered crops from the original recording.

```powershell
python -m controller.demonstration.tracking.review --output outputs/crops --times 0 7.5 8.5 10 13 14
```

Use the frame IDs and source timestamps in `manifest.json`. Frame numbering starts at zero. Add each crop’s top-left offset to its local pixel coordinates before entering them in `tracking.json`.

| Field | What to enter |
|---|---|
| `points` | Frame-zero pixels in `seed_uv_px`. Include 3D coordinates in metres for carton corners. |
| `invalid_intervals` | Hidden points, the first and last affected frames and the reason. Their exported coordinates stay empty. |
| `corrections` | A visible point’s position to restart a lost track. |
| `checks` | Labels for measuring tracking error. Each point and frame pair can serve as a check or a correction, never both. |
| `events` | Frame ranges for grasp, lift-off, transport, placement and release. |

If you change only `checks` or `events`, repeat the export. For changes to the recording, crop, points, corrections or visibility, rerun both commands.
