# Demonstration reconstruction: validation status

Historical reconstruction record: calibration and accepted data remain frozen.
The active runtime has since moved to `environment/`, `controller/` and `rl/`;
the engineered controller was removed. Reconstruction tools now live under
`controller/demonstration/reconstruction/`. Accepted inputs live under
`data/demonstration/`; closed studies are under `outputs/reconstruction_validation/`.
Original paths inside immutable result JSONs identify historical provenance,
not live input paths. See `README.md` for the current runtime.

Calibration, the original controller, and RL are unchanged. This work does not
declare the demonstration-driven manipulation baseline complete.

## Implemented

- `controller/demonstration/pipeline.py`: load frozen demonstrated motion, without
  substituting a container-centre goal, fixed yaw or floor height.
- `controller/demonstration/reconstruction/gap_study.py`: blocked validation of three pose interpolation methods.
- `controller/demonstration/reconstruction/temporal_pose.py`: fixed-camera rigid-pose optimization of missing
  intervals using visible corners and a documented acceleration prior.
- `controller/demonstration/reconstruction/temporal_study.py`: development selection, excluded-pixel audit,
  completely hidden-block checks, and parameter/initialization sensitivity.
- `data/stage4/gap_study.yaml`: input/output configuration. Missing-interval lengths
  come from the data, not hand-chosen task answers.
- `outputs/reconstruction_validation/gap_study/REPORT.md`: validation results; `study.json` additionally
  records every fold, anchor, source hash and diagnostic missing-pose prediction.
- `data/stage4/temporal_study.yaml`: validated numerical and experiment settings;
  comments state units and their experimental rather than physical-limit status.

## Method and evidence

The study uses raw per-frame poses, not temporally smoothed poses. Each contiguous
valid segment is split in half before forming development and audit windows.
Every window has two adjacent anchor frames on each side. Hidden poses are never
passed to the interpolator. Targets are tracked image corners, not estimated 3D
poses treated as ground truth. There is no automatic method selection or promotion.

| Method | Mathematical property | Not guaranteed |
|---|---|---|
| Linear translation + SLERP | Piecewise linear position; spherical rotation interpolation | Correct acceleration or hidden motion |
| PCHIP translation + SLERP | Componentwise monotonicity-preserving cubic position | Globally shape-preserving 3D path or physical correctness |
| PCHIP translation + rotation spline | Continuous angular rate and acceleration | Correct hidden contact transitions |

Primary references: [SciPy PCHIP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html),
[SciPy SLERP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Slerp.html),
[SciPy rotation spline](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RotationSpline.html).

## Findings on this recording

Twenty-frame audit blocks: mean block RMS decreases from **5.10 px** for linear
translation to **4.62 px** for PCHIP + SLERP. Other lengths do not show a consistent
improvement. The 82-frame audit block is in the early near-static interval, so it
does **not** validate the missing placement motion.

Checking the actual gaps against their remaining visible corners gives:

| Missing frames (inclusive) | Available corner observations | Linear + SLERP RMS | PCHIP + SLERP RMS | PCHIP + rotation spline RMS |
|---|---:|---:|---:|---:|
| 197–221 | 0 | untestable | untestable | untestable |
| 232–251 | 6 | 9.93 px | 8.14 px | 8.08 px |
| 305–386 | 164 | 26.74 px | 24.63 px | 27.92 px |

These counts are corner observations across frames, not independent measurements.
Tracking is temporally correlated. Existing pose validity screening also influences
which segments are available for validation. No method resolves the placement gap
convincingly; none removes the approximately 22 mm final support discrepancy.

## Temporal optimization: implemented

Only missing poses are variables. Camera calibration and the two raw pose
estimates on each side of each gap remain fixed. A rotation-vector increment
updates each rigid rotation; translation increments are scaled by the measured
carton diagonal for numerical conditioning. This is conditional gap estimation,
not a refit of all observed poses or a recalibration.

The objective combines:

- **Image agreement:** radial soft-L1 reprojection residuals for valid visible
  corners, using the fixed camera and the measured rigid carton geometry.
- **Motion prior:** time-integrated squared acceleration of all eight rigid
  corners, computed using actual nonuniform timestamps and normalized by the
  carton diagonal. This couples rotation and translation through object geometry.

The acceleration weight has units s³. It expresses a prior, not a measured
acceleration limit. The pixel scale is a robust-loss transition, not a noise
variance or rejection threshold. Neither is selected to obtain task success.
There is no floor, container-centre, desired final pose, grasp or robot constraint
in this objective. [SciPy's documented nonlinear least-squares solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
provides sparse trust-region optimization; the corner-motion prior is our explicit
modeling choice, not a claim that the solver proves the reconstructed motion.

### Validation protocol

1. Partition each actual gap into alternating three-frame development, audit and
   fitting blocks. Exclude **both** development and audit pixels from fitting.
2. Initialize solely from outside raw poses: hidden pixels and hidden-frame poses
   are not read. Select the weight from the predeclared grid using development
   pixels only; nonconverged scored candidates are ineligible.
3. Freeze selection, then score the audit blocks against interpolation on exactly
   the same pixels. Tracking remains temporally correlated, so this is within-video
   predictive evidence, not independent 3D ground truth.
4. Repeat the previous completely hidden-block tests. They are already-exposed
   comparative checks, not a new untouched test set. The long static block still
   does not establish accuracy of moving placement.
5. Refit all available pixels after evaluation, then vary regularization,
   initialization and robust-loss scale. Report fitting error separately and
   label all resulting poses as inferred and not metric-validated.

Some initial full-data fits exhausted a 200-evaluation numerical budget. The
retained convergence run at `outputs/reconstruction_validation/temporal_study/`
increases that budget to 1,000 without
changing the objective, selection grid, tolerances or holdout split. Its report
records unsuccessful fits rather than silently accepting them.
All **49 fits** in the convergence run terminated successfully with positive
corner depths. **52 targeted tests pass**, including held-out-data isolation,
solver-budget failure handling and an end-to-end synthetic study. Input and
snapshot hashes were verified after the real-video run.

See the [completed temporal-study report](outputs/reconstruction_validation/temporal_study/REPORT.md).

On **54 excluded placement-gap corner observations**, the selected method reduces
RMS from **24.24 px to 4.80 px**. Neither of the other two actual gaps has audit
corner observations under this split; they are not independently validated.
The selected weight is at the grid's lower boundary, not an established optimum.

This image-space improvement is not enough to authorize robot execution. The
transport gap has just six usable corner observations, and changing the tested
regularization weight changes its inferred carton-origin position by up to
**139 mm**. The fully unobserved gap remains prior-driven even if different
settings agree. Placement sensitivity reaches **200 mm and 55.91 degrees** across
the tested settings despite all fits converging. These differences are sensitivity
measurements, not known errors relative to ground truth or confidence bounds.
The approximately 22 mm final support discrepancy is unchanged
because the final observed pose is not optimized or snapped to a plane.

The visible evidence is specifically:

| Gap | Tracked carton corners available |
|---|---|
| 197–221 | None in all 25 frames |
| 232–251 | A, D, E in two frames; none in the other 18 |
| 305–386 | Only A and D in each of the 82 frames |

Two image corners alone do not uniquely determine a general six-degree-of-freedom
pose. The motion prior supplies missing constraints but does not turn them into
observations. The full placement fit's **0.035 px** training residual must therefore
not be presented as recovered 3D accuracy.

Improvement is also not uniform: on the reused completely hidden audit blocks,
20-frame mean RMS improves from 4.62 to 4.32 px, whereas 25-frame and 82-frame
results worsen from 3.58 to 3.94 px and 4.64 to 5.82 px respectively.

### Decision: stop reconstruction iteration and test in simulation

The earlier execution restriction above applies to claims of validated metric
reconstruction, not to explicitly provisional simulation experiments. It must not
be used to keep the project in an indefinite perception-improvement loop.

The final bounded natural-texture test used SIFT, reserved feature correspondences,
RANSAC homography fitting, planar pose ambiguity checks and independent original
corner checks. **0/127 missing-pose frames passed all gates.** Frames without any
original visible corner cannot satisfy that protocol's independent corner gate;
this is not proof that all texture methods are infeasible. Three of six visible
control frames passed. Protocol, candidates and hashes are preserved in
`outputs/reconstruction_validation/texture_study/`. This experiment is closed; no threshold retuning.

`data/demonstration/reference.json` freezes 451 source-timed poses:
324 original image-derived estimates and 127 explicitly labelled PCHIP/SLERP
inferences. None is promoted to metric ground truth. The final pose is unchanged;
there is no support-plane snap. Temporal fits remain diagnostic because of their
large prior sensitivity, despite their lower sparse pixel residuals.

The simulation controller and paired benchmark are documented in
[README.md](README.md). They permit failure, including zero
success, without altering the source motion to manufacture task completion.
Calibration, original observations and the preserved controller remain unchanged.

## Reproduce

```powershell
python -m controller.demonstration.reconstruction.gap_study --config data/stage4/gap_study.yaml
python -m controller.demonstration.reconstruction.temporal_study --config data/stage4/temporal_study.yaml
python -m pytest tests/test_temporal_pose.py tests/test_stage4.py tests/test_gap_study.py -q
```

The study refuses to overwrite an existing output directory. Set a new `output`
path in a copied YAML configuration when rerunning.

Both studies keep the original observations, calibration, trajectory and controller
unchanged. Retained study results record hashes, library versions, solver
termination details, per-frame inference labels and sensitivity results. Superseded
trials and duplicate snapshots were removed; these reports are evidence, not runtime inputs.
