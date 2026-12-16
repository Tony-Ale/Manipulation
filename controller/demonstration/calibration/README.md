# Calibration and a new demonstration

Run `python -m controller.demonstration.calibration`. All user settings are in
`configs/calibration.yaml`; `--config PATH` selects a different experiment file.
There are no per-module calibration CLI wrappers.

## Calibration stages

Set `action` to one reviewed stage at a time. This is intentionally not an
unattended chain: fitting requires measured geometry and checked image labels.

| Action | Existing implementation | Output / next step |
| --- | --- | --- |
| `extract` | Timestamp-based full-resolution extraction | Frames/contact sheets; manually label multiple carton faces |
| `crop` | Pixel-coordinate review crop | `crop.png`; inspect the original pixel labels |
| `refine` | Local image-edge refinement | `refined_annotations.json`; review changes before fitting |
| `fit` | Multi-face robust bundle adjustment and leave-one-view-out checks | Camera JSON, overlays, screening report |
| `diagnose` | Training model comparison and pilot sensitivity | Diagnostics/report; no camera promotion |

The default fit remains **pinhole, free aspect**, using the existing mathematical
functions unchanged. Failed screening still exits with code 2 and records a
provisional result. It must not be presented as metric-validated calibration.
Existing output files are not overwritten. Use a fresh output directory for each fit.

## Reviewing corners

Each corner pairs its measured position in metres (`xyz_m`) with its image
coordinates in pixels (`uv_px`). To refine the training labels, set `action` to
`refine` and `output` to the annotations' directory so relative image paths still work.
Review `refined_annotations.json` before using it as the `annotations` input for a fit.

If a corner moves, `manual_uv_px` keeps the original pixel coordinates.
Each pass starts from the manual marks and accepts shifts of at most 10 pixels.
Refinement leaves corners marked `"fixed": true`, reserved check points and
all validation views untouched.

For a new recording, change video/pilot paths, extraction times, labels and output.
Use its actual image resolution, measured object geometry and source hashes in
the annotation document. `data/annotations/calibration.json` illustrates the
schema, not labels to reuse blindly. Confirm matching lens/zoom/focus/resolution
between calibration and demonstration. Natural corners and review remain manual;
this cleanup does not replace them with an automatic detector.

## Retained downstream path

1. Review frames and create tracking labels/events (`tracking.review`, `data.py`).
2. Track the labelled points with Lucas–Kanade optical flow (`tracking.optical_flow`).
3. Review/export observations with `tracking.export`; retain rejected/occluded labels.
4. Recover poses with `reconstruction.run` and the selected camera. Its report gives pose coverage, reprojection errors and sensitivity to calibration.
5. Build reviewed semantic graphs using `graphs.run` and event/contact annotations.
6. Review the task plan. The original reference was assembled manually. To repeat
   that choice for the pilot, use `controller.demonstration.export_reference`
   and set `demonstration` in `configs/controller.yaml` to the exported file.
7. Use `environment.run`, then train/evaluate through the existing RL commands.

The [reviewed calibration labels](../../../data/annotations/calibration.json) and [pilot checks](../../../data/annotations/pilot_checks.json) contain the measurements and paths to the images.
