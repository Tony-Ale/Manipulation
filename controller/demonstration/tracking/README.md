# Marker-free 2D observations

Run commands from the project root. This stage tracks image points and records
event intervals. It does **not** estimate camera properties, recover a 3D
trajectory, infer measured contact forces, or advance the simulation stages.

The reviewed pilot observations are in `data/demonstration/tracking/`. The final
run matches manual labels to sequential frame IDs using source timestamps.
Superseded tracking runs have been removed. Original paths in retained result
JSONs record provenance, not current input locations.

## Files and responsibilities

| Module | Responsibility |
| --- | --- |
| `data.py` | Validate labels, verify video fingerprint, stream frames and transform pixels |
| `review.py` | Extract native-pixel crops and numbered contact sheets |
| `cotracker_run.py` | Run the official CoTracker3 online predictor on bounded windows |
| `lk.py` | Forward/backward Lucas–Kanade fallback, with explicit manual reseeding |
| `export.py` | Apply validity labels, score reserved checks, write observations/events/video |

Annotations live in `data/stage3/annotations.json`. Carton A–F refer to measured
cuboid corners. R0–R3 are **image-space** container-opening references, not a
claim that the deformable container has precisely known 3D landmarks.

Coordinates in saved outputs always refer to the original 3840 × 2160 image.
The fixed crop and resize are internal working transforms; their half-pixel
mapping is tested. The original video is never modified.

## Run

Use a **new output directory** for every run; existing results are protected.
Run video-processing jobs serially on this PC. Single-threaded FFmpeg decoding
avoids the large buffer allocation encountered with default 4K decoding.

```powershell
# Optional crop extraction for label inspection.
python -m controller.demonstration.tracking.review --output outputs/tracking/my-crops --times 0 7.5 8.5 10 13 14

# Primary learned tracker, in the separate Torch environment.
.\.venv-calibration\Scripts\python -m controller.demonstration.tracking.cotracker_run --output outputs/tracking/my-cotracker

# CPU optical-flow fallback, in the main project environment.
python -m controller.demonstration.tracking.lk --output outputs/tracking/my-lk

# Review either completed backend run; example for the fallback.
python -m controller.demonstration.tracking.export --run outputs/tracking/my-lk --output outputs/tracking/my-review

python -m pytest tests/test_stage3.py -q
```

CoTracker is optional for the main project environment. Its isolated environment
requires PyTorch, NumPy, OpenCV, psutil and the official repository installed
with `pip install --no-deps -e .codex-temp/co-tracker`. The tested source revision
is `82e02e8029753ad4ef13cf06be7f4fc5facdda4d` from
<https://github.com/facebookresearch/co-tracker>. Clone/check out that revision
before installation on a fresh machine. The run records the dependency version
and source revision; do not substitute a different implementation silently.

The first learned-model run downloads `scaled_online.pth` from the official
Facebook CoTracker3 Hugging Face repository to
`.codex-temp/cotracker-checkpoints/`. Subsequent runs reuse it. SHA-256:
`205d34789f19699d64b22cf93f9b697f15f28d4025240e31532e504109837218`.
No images are uploaded. Previously removed calibration-model checkpoints are
not required or downloaded. `--limit 24` makes a short benchmark, not a complete
tracking run, and the exporter rejects it as a final result.

## Review policy

- Seeds initialize tracking. Corrections are explicit later-frame observations.
- LK corrections reseed and propagate forward. CoTracker's raw run uses initial
  seeds only; the exporter changes only the explicitly corrected frames. It
  never invents a smooth correction trajectory between anchors.
- A lost LK point remains invalid until reseeded; ending an occlusion interval
  does not automatically reacquire it. CoTracker can propose reacquisitions,
  which still require visual review.
- Occlusion/blur intervals override model visibility. Rejected observations have
  `uv_px: null`, a reason, and a false validity flag. Raw model coordinates remain
  available in the backend NPZ for audit, not as accepted measurements.
- Check labels cannot also be correction labels at the same point/frame. Their
  coverage is reported alongside error, so rejecting observations cannot create
  a misleading zero-error score. These approximate development labels are not
  an independent physical accuracy benchmark.
- Event labels are intervals in actual decoded timestamps, not exact contact
  measurements. Placement contact is hidden by the container wall.

Changing seeds, point identities, ROI or source video requires rerunning the
backend. Changing LK correction anchors or invalid intervals also requires a rerun. Check labels and
event annotations can be revised without rerunning inference. Preserve old
outputs when reviewing a revised annotation set.

## Output contract

`observations.json` contains point definitions, source hashes, per-frame source
timestamps and valid/null 2D coordinates. `events.json` contains event windows
and their visual evidence. `summary.json` reports coverage and reserved-check
errors. `tracking_review.mp4` and `contact_sheet.jpg` show accepted observations;
the movie is a constant-frame-rate review copy, not a replacement timing source.
`REPORT.md` explains results and limits. A report is written only after the
encoded movie has been decoded and its complete frame count verified.

The raw backend retains `input_annotations.json`, `raw_tracks.npz` and `run.json`.
An interrupted directory without `run.json` is **not a completed run**.

Stage 2 calibration remains provisional and failed screening. Stage 3 visibility
flags are tracking decisions, not certificates of geometric accuracy. Stage 4
must preserve missing-data intervals and separately validate any pose estimates.
