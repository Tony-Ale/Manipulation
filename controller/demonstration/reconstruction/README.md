# Provisional 3D trajectory recovery

This stage estimates carton poses from Stage 3's visible image points and the
existing camera calibration. It processes the complete recording, but a processed
frame need not have a valid pose. Missing observations remain gaps.

**Current result:** `data/demonstration/reconstruction/`. The implementation is complete for
diagnostic reconstruction; neither the metric trajectory nor the container/world
reference is accepted for robot execution. Stage 2 calibration failed screening.

## Run and view

Separate gap-reconstruction experiments are available in `gap_study.py` and
`temporal_study.py`. They do not overwrite the accepted reconstruction or make it
robot-ready. The temporal study uses `data/stage4/temporal_study.yaml`:

```powershell
python -m controller.demonstration.reconstruction.temporal_study --config data/stage4/temporal_study.yaml
```

Choose a fresh output directory in a copied configuration to rerun. See
[reconstruction validation](../../../RECONSTRUCTION_VALIDATION.md) for the mathematical
objective, excluded-pixel tests, sensitivity, and interpretation limits. An output
whose `study.json` still says `running` is not a completed experiment.

From the project root in PowerShell, using the existing main environment:

```powershell
# Watch the completed reprojection and synchronized 3D visualization.
Start-Process ".\data\demonstration\reconstruction\reprojection.mp4"

# Reproduce everything in a NEW directory (no downloads or vision checkpoints).
python -m controller.demonstration.reconstruction.run --output outputs/reconstruction/my-run

# Numerical diagnostics only; does not generate the visualizations.
python -m controller.demonstration.reconstruction.run --output outputs/reconstruction/my-diagnostics --no-render

# Stage 4 synthetic and end-to-end tests.
python -m pytest tests/test_stage4.py -q
```

Existing output directories are never overwritten. An interrupted directory
without a final report/summary is not a completed run. The main project's
installed OpenCV, NumPy and SciPy dependencies are sufficient; CoTracker is not
required. There are no cloud calls or source-video changes.

Optional CLI inputs are `--observations`, `--annotations`, `--camera` and
`--reference`. Defaults are the verified Stage 3 observations, their original
annotations, `data/demonstration/calibration/camera.json`, and
`data/stage4/container_reference.json` respectively. Source hashes, point IDs,
dimensions, timestamps and coordinate spaces must agree.

## Code responsibilities

| File | Responsibility |
| --- | --- |
| `pose.py` | Pose candidates, deterministic outlier consensus, ambiguity tests, transforms and segment-local smoothing |
| `run.py` | Input validation, complete trajectory, fixed-camera sensitivity, reference/support checks and reporting |
| `visualize.py` | Streamed reprojection movie, fixed isometric 3D view and contact sheet |
| `tests/test_stage4.py` | Known-pose recovery, outliers, ambiguity, missing-data handling, transforms, provenance and video verification |

## Pose estimation and screening

At least four visible known carton corners are required. SQPnP supplies initial
candidates; IPPE adds planar alternatives, and AP3P adds minimal nonplanar
alternatives. With five or six observations, four-point subsets provide a small,
deterministic consensus search. Candidate selection uses the observed points,
not reserved check labels. LM refinement uses the selected inliers.

Candidates must have positive depth, at least four inliers and acceptable image
residuals. Distinct, similarly fitting solutions are marked ambiguous instead of
silently selecting one. Additional broad speed/rotation gates screen consecutive
poses; no velocity is inferred across a missing frame. All thresholds are frozen
in `Gates` and saved in `inputs.json`; they are exploratory diagnostic screens,
not certified physical accuracy bounds. The defaults were not loosened to pass
the pilot.

Five-frame smoothing operates only within contiguous valid segments. Translation
is averaged and orientation uses a rotation mean, not an average of Euler angles.
A smoothed candidate failing reprojection/depth checks falls back to the raw pose.
Both versions are saved. There is **no interpolation** across missing intervals.
The video shows raw poses, so smoothing does not conceal image-fitting errors.

Method reference: [OpenCV PnP documentation](https://docs.opencv.org/4.12.0/d5/d1f/calib3d_solvePnP.html).

## Coordinate contract

`T_destination_source` maps source coordinates into destination coordinates:

`p_destination = R_destination_source @ p_source + t_destination_source`.

- Translations: metres. Quaternion order: **XYZW**. Matrices: 4 x 4, right handed.
- Camera frame: X right, Y down, Z forward.
- Carton frame: origin A on the top face; X toward B (128 mm), Y toward D
  (89 mm), Z into the carton (40 mm). The carton centre is half its dimensions,
  not the transform's translation, which locates corner A.
- Approximate container frame: origin on its interior floor below the back hinge
  corner; X toward the left rim (207 mm), Y toward the right rim (205 mm), Z up.
  The near-square edge assignment is an explicit convention, not a verified
  length/width identity in the recording.
- Relative pose: `T_container_carton = inverse(T_camera_container) @ T_camera_carton`.
- No accepted world-to-robot, camera-to-robot or gripper transform is supplied.
  The old table height is not used; this demonstration was recorded on the floor.

## Container and support limitations

The reference uses a separately documented **idealized rectangular opening** at
52 mm above the interior floor. The rim pixels are approximate visual junctions;
folded walls, thickness and deformation mean they are not exactly surveyed 3D
landmarks. The existing Stage 3 points are not silently reclassified as measured
geometry. Even a low residual cannot validate this reference.

Explicit initial/final support intervals compare the predicted lowest carton
corner with visually inferred support heights. They do not constrain or correct
the pose. Offsets can come from the camera, carton pose, reference hypothesis or
hidden support assumption. There is no force/contact measurement.

## Outputs and interpretation

- `trajectory.json`: per-frame raw and smoothed poses, diagnostic validity,
  separate rejected candidates, point identities, segment IDs and calibration
  sensitivity. Invalid accepted poses are null. `metric_valid` stays false.
- `container_reference.json`: the fitted approximate reference and its assumptions.
- `pose_checks.json`: projection errors against reserved manual development labels.
- `support_checks.json`: offsets from the explicitly inferred support surfaces.
- `inputs.json`: frozen camera/reference inputs, hashes, OpenCV version and gates.
- `summary.json` and `REPORT.md`: coverage, errors, failures and remaining limits.
- `reprojection.mp4`: original-video crop plus synchronized 3D carton pose.
  Yellow edges are projected carton geometry, including predictions behind the
  hand. Blue edges are the approximate container. They are not new observations.
- `trajectory_3d.png`: fixed equal-scale isometric camera-frame centre trajectory,
  with separate coloured/time-labelled segments and a model-scale bar.
- `contact_sheet.jpg`: a quick full-clip review.

The movie is a constant-frame-rate review copy. Original source timestamps in the
JSON and on-screen overlay remain authoritative. All encoded frames and dimensions
are checked after writing; odd image heights are padded rather than cropped.

Sensitivity uses the nominal camera and the 22 existing leave-one-training-view-out
cameras, with nominal inlier identities held fixed. The container reference is
refitted with each corresponding camera when reporting relative sensitivity.
Failures are counted. Spans are neither confidence intervals nor measured errors.
Good 2D tracking, low reprojection error and passing synthetic tests do not replace
independent validation of the real camera or physical trajectory.
