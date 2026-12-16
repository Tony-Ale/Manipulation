# Tracking results

Lucas–Kanade optical flow tracked six carton corners and four points on the container rim across **451 frames**. In **324 frames**, at least four carton corners were visible and usable for [3D reconstruction](../reconstruction/REPORT.md).

## When the task events occurred

The [event labels](events.json) use timestamps from the original recording. Each interval covers a visible change in the task.

| Event | Frames | Time in seconds | Observation |
|---|---:|---:|---|
| Grasp | 113–132 | 3.858–4.492 | The hand closes around the carton. |
| Lift-off | 192–207 | 6.491–6.991 | The carton leaves the floor. |
| Transport | 207–297 | 6.991–9.991 | The carton moves over the opening and starts descending. |
| Placement | 312–342 | 10.491–11.490 | The carton settles inside. The rim hides the contact with the floor. |
| Release | 372–387 | 12.490–12.990 | The hand withdraws and the carton stays inside. |

## How often each point was visible

| Carton corner | Usable frames | Rim point | Usable frames |
|---|---:|---|---:|
| A | 90.5% | R0 | 57.9% |
| B | 39.2% | R1 | 63.9% |
| C | 38.6% | R2 | 38.6% |
| D | 90.5% | R3 | 38.6% |
| E | 58.1% | | |
| F | 57.6% | | |

The [observations](observations.json) retain the frame numbers, timestamps and pixel positions. Missing points have a `null` position and a reason for exclusion.

[Tracking guide](../../../controller/demonstration/tracking/README.md) · [Review notes](REVIEW_NOTES.md)
