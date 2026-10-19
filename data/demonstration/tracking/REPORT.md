# Stage 3: reviewed 2D tracking

Backend: lucas_kanade. All 451 source frames processed.
No accepted metric 3D pose or contact-force inference is produced.

## Visibility coverage

| Point | Usable fraction |
| --- | ---: |
| A | 90.5% |
| B | 39.2% |
| C | 38.6% |
| D | 90.5% |
| E | 58.1% |
| F | 57.6% |
| R0 | 57.9% |
| R1 | 63.9% |
| R2 | 38.6% |
| R3 | 38.6% |

Frames with at least four carton observations: 324/451.
Frames whose observed carton corners span three dimensions: 260/451.
Four points alone do not establish a reliable 6D pose or noncoplanarity.
Invalid observations are null, not interpolated. Raw backend predictions are retained separately.
Manual correction frames are not used as check labels. Corrections in this exporter affect only
the labelled frame; the LK backend additionally propagates its manually reseeded tracks.

## Reserved development checks

Usable: 20/20; RMS: 3.281947427439317 px; maximum: 6.51624835166202 px.
These are approximate visual labels, not physical ground truth. Start/end checks alone do not
validate the transport interval; inspect the overlay and retain motion-blur gaps.

## Event windows

- grasp: 3.858–4.492 s. Hand closes around carton; exact force/contact onset is not measurable from RGB.
- lift_off: 6.491–6.991 s. Carton leaves floor; blur limits onset precision.
- transport: 6.991–9.991 s. Raised carton moves above the container and begins descent.
- placement: 10.491–11.490 s. Carton settles inside container; bottom contact is occluded, so this is inferred.
- release: 12.490–12.990 s. Hand withdraws; carton remains in container.

## Reproduction and limits

Source SHA-256: `f5a53343283cdf23cd99d8aefd342d9796101f1c9d87da7fb2032b7951f0416a`.
Backend provenance and runtime: `outputs/stage3/lk_aligned/run.json`.
The movie is a cropped, constant-frame-rate review copy; frame IDs and source timestamps
in observations.json remain authoritative. The original recording is unchanged.
Stage 2 calibration remains provisional and failed screening. These observations support
2D analysis, not a claim of accurate metric reconstruction. Container references describe
a deformable opening in image space, not exact measured 3D landmarks.
