# Calibrate the camera

The solver uses the carton’s measured dimensions and labelled corners in several images to estimate how the camera projects 3D points onto the image.

To rebuild the simulation reference from a fresh clone, use the [saved camera fit](../../../data/demonstration/calibration/camera.json) and continue to [3D reconstruction](../reconstruction/README.md).

## Repeat the camera fit

Place the original `calibration.mp4`, `calibration_2.mp4` and `pilot.mp4` in `Humaniod project/`. The [reviewed labels](../../../data/annotations/calibration.json) identify both calibration recordings by their SHA-256 hashes.

In [configs/calibration.yaml](../../../configs/calibration.yaml), leave `action` at `fit` and choose an empty or new output directory. Run this command from the repository root.

```powershell
python -m controller.demonstration.calibration
```

The default fit uses a pinhole camera with separate horizontal and vertical focal lengths. It writes `camera.json`, image overlays and `REPORT.md` under `outputs/calibration/`.

In the [pilot fit](../../../data/demonstration/calibration/REPORT.md), prediction errors for two reserved corners exceeded the 20-pixel limit. The command saves the fit before returning exit code `2`. Reconstruction uses this fit to estimate motion relative to the container. Absolute depth remains unverified.

## Prepare new labels

Use the same lens, zoom, focus and resolution for calibration and the demonstration. Select one `action` at a time and rerun the command above.

1. **Extract frames.** Set `video` to the calibration recording and `pilot` to the demonstration. Set the sampling times under `extract` and run that action to save full-resolution images. Use `crop` to inspect individual corners.
2. **Label the carton.** Record its dimensions and pair each corner’s 3D position in metres (`xyz_m`) with its original image coordinates (`uv_px`). Include the recording paths and hashes. Use at least six training views and three validation views. Each validation view needs four or more fitted corners spanning three dimensions and at least one separate check corner.
3. **Refine and review.** For `refine`, set `output` to the folder containing the labels. Review `refined_annotations.json` before selecting it as `annotations`. Refinement preserves fixed points, check corners and validation views.
4. **Fit and check.** Select a fresh output folder for `fit`. To check sensitivity to the camera model, run `diagnose` in a separate folder with the chosen camera file and [pilot check labels](../../../data/annotations/pilot_checks.json).

Next, [track the carton and container](../tracking/README.md) in the demonstration.
