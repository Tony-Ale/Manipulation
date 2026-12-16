# Tracking review

The visual review covered 12 frames across the full recording and 22 closer views of lift-off, transport and descent. The accepted tracks followed the visible carton corners. Motion blur, the hand and the rim obscured several corners during the carry.

## Check against manual labels

The tracker was checked against 20 manually marked points across frames 30, 177, 267, 297 and 418. These points were reserved for review and excluded from track corrections.

| Difference from the labelled position | Original image pixels |
|---|---:|
| Root mean square | 3.28 |
| Maximum | 6.52 |

In 260 frames the visible carton corners spanned more than one face plane. The [pose solver](../../../controller/demonstration/reconstruction/README.md) also checks whether corners on a single plane give a unique pose.

For frame-by-frame comparisons, use the timestamps in [observations.json](observations.json). The review video plays at a constant frame rate, while the original recording has variable intervals between frames.

[Tracking results](REPORT.md) · [Manual labels](../../annotations/tracking.json)
