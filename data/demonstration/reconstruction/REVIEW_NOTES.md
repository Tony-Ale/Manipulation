# Reconstruction checks

The review compared the projected carton edges with visible edges during pickup, transport, descent and release. Each of the four continuous segments ends where too few corners remain visible for a pose estimate.

## Image agreement

The 20 [reserved labels](../tracking/REVIEW_NOTES.md) gave a root mean square projection error of **4.68 pixels** and a maximum of **9.60 pixels**. These figures measure agreement with the image. Two further checks examined how the estimated positions changed in 3D.

## Sensitivity to camera calibration

The nominal camera and 22 alternative fits each produced poses for all 324 usable frames. The largest separation between estimates of the carton’s centre in the same frame was **83.36 mm**. This measures sensitivity to the [camera fit](../calibration/REPORT.md).

## Support height

The solver estimated the carton’s lowest corner without forcing it to the support surface. The table shows its median height above the expected surface when the carton appeared to be resting.

| Moment | Surface | Median height |
|---|---|---:|
| Before pickup | Floor | 17.94 mm |
| After placement | Container floor | 23.40 mm |

These offsets explain why the controller uses the video for relative motion and checks physical support through contacts in simulation.

[Reconstruction results](REPORT.md) · [Inputs and support checks](inputs.json)
