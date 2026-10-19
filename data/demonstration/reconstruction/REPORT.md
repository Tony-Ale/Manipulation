# Stage 4: provisional 3D pose recovery

The implementation has processed all 451 source frames. This is a diagnostic
reconstruction, **not an accepted metric or robot-ready trajectory**.

- Poses passing image/ambiguity/motion gates: 324/451, in 4 separate segments.
- Rejected frames: {'insufficient_points': 127}.
- Median inlier reprojection RMS: 3.6177238026788805 px.
- Reserved manual checks usable: 20/20; projection RMS 4.68455330506853 px,
  maximum 9.602857635221184 px. These are not independent physical ground truth.
- Camera variants: 23, from existing leave-one-training-view-out calibration.
- Largest camera-frame centre sensitivity span: 0.0833572022149783 m.
  This span is not a confidence interval or a measured physical error.

## Interpretation

Stage 2 calibration remains provisional. Low image residual does not establish accurate depth.
The nominal camera is the previously retained audited geometric camera; it was not selected
using this demonstration. Camera sensitivity failures are counted rather than hidden.

The container reference is an explicitly approximate rectangular-opening hypothesis using
measured interior dimensions and visually identified rim junctions. Its planar fit RMS is
5.483839265230292 px. Folded cardboard and uncertain corner positions are not an
accurately surveyed world frame. No robot transform, trustworthy floor-contact estimate,
or accepted metric container-relative motion is produced.

Support consistency checks, where explicitly annotated, are in `support_checks.json`.
They compare predicted lowest carton corners with visually inferred support and do
not force contact into the solution. A nonzero offset can reflect errors in the
carton pose, camera, reference geometry, or support assumption; it does not isolate
the cause. Offsets in metres: [0.01794387739963485, 0.023398745531425763].

Invalid frames have null accepted poses. Diagnostic rejected candidates remain separately
labelled. There is no interpolation across gaps. Raw and segment-smoothed poses are both
retained; the reprojection movie shows raw accepted diagnostic poses so smoothing cannot
hide fitting errors. Thin projected box edges behind the hand are model predictions,
not newly observed corners. Synthetic tests validate algorithms, not this recording's accuracy.

## Files

- `trajectory.json`: raw/smoothed poses, XYZW quaternions, inlier IDs, validity, segments and sensitivity.
- `container_reference.json`: approximate reference fit and the full geometric assumption.
- `pose_checks.json`: reserved-label projection errors, including unavailable checks.
- `reprojection.mp4`, `contact_sheet.jpg`, `trajectory_3d.png`: visual review outputs when rendering is enabled.
- `inputs.json`: frozen camera, reference, source hashes and fixed diagnostic gates.

Pose candidate generation follows the [OpenCV PnP documentation](https://docs.opencv.org/4.12.0/d5/d1f/calib3d_solvePnP.html).
Four-point planar and nonplanar ambiguity is checked explicitly; geometric gating is not
equivalent to metric validation. Earlier Stage 2/3 inputs and outputs are unchanged.
