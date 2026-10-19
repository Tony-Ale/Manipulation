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
Existing output files are not overwritten. For `refine`, set `output` to the
annotations' parent directory: image/video paths in annotations are relative to
that directory. Other stages normally use a fresh output directory.

For a new recording, change video/pilot paths, extraction times, labels and output.
Use its actual image resolution, measured object geometry and source hashes in
the annotation document. `data/stage2/audited_annotations.json` illustrates the
schema, not labels to reuse blindly. Confirm matching lens/zoom/focus/resolution
between calibration and demonstration. Natural corners and review remain manual;
this cleanup does not replace them with an automatic detector.

## Retained downstream path

1. Review frames and create tracking labels/events (`tracking.review`, `data.py`).
2. Track points (`tracking.lk`, or CoTracker with its separate dependency/checkpoint).
3. Review/export observations with `tracking.export`; retain rejected/occluded labels.
4. Recover poses using `reconstruction.run` and the selected camera; review geometry
   and gap sensitivity with the retained reconstruction/temporal tools.
5. Build reviewed semantic graphs using `graphs.run` and event/contact annotations.
6. Assemble and review the self-contained simulation reference,
   then point `controller.yaml: demonstration` at it. This final promotion was
   manual in the existing project; it is not an automated new-video export command.
7. Use `environment.run`, then train/evaluate through the existing RL commands.

See the tracking, reconstruction and graph READMEs for their inputs. Historical
`data/stage*` filenames are still real input files, not stages that should be
deleted merely because their outputs have been frozen.

## Cleanup boundary

Removed the unused GeoCalib/AnyCalib experiment code and the pilot-specific
`prepare_refinement` merger. Neither participates in the selected camera fit or
the reusable new-video pipeline. Their result files and original annotations were
not deleted. Retained refinement/sensitivity mathematics and tests, because they
can help validate new recordings. Single-face mathematical routines remain where
they supply multi-face fitting or independent regression tests; they no longer
have competing command-line entry points.

Source hashes are informational experiment records, not checkpoint-loading gates.
The simulation reference loads directly without requiring historical source copies.
Old manifests are untouched; model spaces and saved normalization remain checked
by the policy loader.
