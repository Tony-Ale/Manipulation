# Camera calibration results

The [camera model](camera.json) was fitted to 22 views of a **128 × 89 × 40 mm** carton. Eight additional views tested how accurately the model projected the carton’s corners back onto the image.

| Check | Result | Target |
|---|---:|---:|
| Root mean square error on fitted views | 8.11 px | — |
| Root mean square error on validation faces | 7.81 px | ≤ 10 px |
| Reserved corners within 20 px | 6 of 8 | 8 of 8 |

## Depth check

In each validation view, one corner was left out of the pose fit. The distance between its predicted and labelled positions measures the projection error at that corner.

| Validation view | Error |
|---|---:|
| `capture2_02` | **29.47 px** |
| `capture2_14` | 13.89 px |
| `capture2_19` | 15.65 px |
| `capture1_holdout_08` | 16.48 px |
| `capture1_holdout_34` | 9.17 px |
| `capture1_holdout_80` | 14.81 px |
| `confirmation_14_5` | 7.35 px |
| `confirmation_71_5` | **35.70 px** |

Two corners exceeded the limit. The fit provides an estimate of relative motion for simulation. Absolute depth remains unverified. The validation views came from the same recording sessions as the fitting views.

All 22 fits that omitted one training view succeeded. Across these fits, the horizontal and vertical focal lengths varied by 6.83% and 6.27%, respectively.

[Repeat the calibration](../../../controller/demonstration/calibration/README.md) · [See how the camera fit affects reconstruction](../reconstruction/REVIEW_NOTES.md)
