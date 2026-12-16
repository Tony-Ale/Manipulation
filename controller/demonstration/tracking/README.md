# Track the carton and container

Lucas–Kanade optical flow follows six carton corners and four points on the container rim. Manual labels mark when a point disappears, where it reappears and when the hand grasps or releases the carton.

The [saved observations](../../../data/demonstration/tracking/observations.json) and [event times](../../../data/demonstration/tracking/events.json) are ready for [3D reconstruction](../reconstruction/README.md) and [task graphs](../graphs/README.md).

## Repeat the tracking

Use the original `Humaniod project/pilot.mp4`. The tracker checks the recording against the hash in [tracking.json](../../../data/annotations/tracking.json). Run both commands from the repository root with new output folders.

```powershell
python -m controller.demonstration.tracking.optical_flow --output outputs/tracks
python -m controller.demonstration.tracking.export --run outputs/tracks --output outputs/tracking
```

The first command saves `raw_tracks.npz`. The second exports `observations.json`, `events.json` and `tracking_review.mp4`. The [tracking report](../../../data/demonstration/tracking/REPORT.md) shows how often each corner stayed visible and how closely the tracks matched the reserved labels.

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
