# Multi-face calibration

Status: **provisional_failed_screening**.

Ready for metric reconstruction: **False**.

Dimensions held fixed at 128 x 89 x 40 mm. No videos modified.

Joint training RMS: 8.11 px (robust loss, 5 px scale).

## Screening

- monotonic_radial_mapping: PASS
- held_out_face_rms_at_most_10px: PASS
- at_least_three_held_out_depth_checks: PASS
- all_held_out_depth_checks_at_most_20px: FAIL
- no_leave_one_out_failures: PASS
- focal_span_at_most_10percent: PASS
- no_parameter_bound_hit: PASS
- initialisation_focal_span_at_most_1percent: PASS

Leave-one-view-out focal spans: [0.06830655348239591, 0.06274248167456829].

## Per-view results

| Frame | Split | Fitted-point RMS (px) | Reserved-corner errors (px) |
|---|---|---:|---|
| capture2_01 | train | 15.72 | none |
| capture2_03 | train | 6.30 | none |
| capture2_13 | train | 11.46 | none |
| capture2_22 | train | 16.83 | none |
| capture2_04 | train | 5.81 | none |
| capture2_07 | train | 2.46 | none |
| capture2_09 | train | 10.70 | none |
| capture2_11 | train | 2.41 | none |
| capture2_12 | train | 2.09 | none |
| capture2_21 | train | 3.64 | none |
| capture1_view_01 | train | 6.40 | none |
| capture1_view_11 | train | 4.71 | none |
| capture1_view_12 | train | 7.86 | none |
| capture1_view_13 | train | 8.24 | none |
| capture1_view_16 | train | 7.48 | none |
| capture1_view_33 | train | 5.10 | none |
| capture1_view_02 | train | 1.57 | none |
| capture1_view_04 | train | 6.34 | none |
| capture1_view_23 | train | 2.15 | none |
| capture1_view_25 | train | 3.74 | none |
| capture1_view_27 | train | 0.92 | none |
| capture1_view_31 | train | 2.93 | none |
| capture2_02 | validation | 9.83 | 29.47 |
| capture2_14 | validation | 7.91 | 13.89 |
| capture2_19 | validation | 5.53 | 15.65 |
| capture1_holdout_08 | validation | 5.87 | 16.48 |
| capture1_holdout_34 | validation | 3.48 | 9.17 |
| capture1_holdout_80 | validation | 4.69 | 14.81 |
| confirmation_14_5 | validation | 6.00 | 7.35 |
| confirmation_71_5 | validation | 13.91 | 35.70 |

Green: fitted labels; yellow: fitted projections. Magenta: reserved labels; red: reserved predictions.

## Interpretation

Image-only review completed before new camera fitting. Measured dimensions remain fixed. Existing validation labels are frozen. New confirmation frames are excluded from fitting and model selection; they are temporally near training poses, not independent recording sessions. The six historical checks are development evidence, not blind tests.

- Manual corner annotations and carton rigidity are approximate; the dimensions are fixed, not estimated.
- Held-out frames may be near training times in the same recording; check the annotation policy for the split history.
- Single-face training views supplement the multi-face geometry; held-out observations never enter intrinsic fitting.
- Some held-out poses may use only four fitted corners; reserved corners provide limited validation.
- The chosen low-order lens model is an assumption, not proof of full-field lens accuracy.
- A good corner prediction does not establish metric depth accuracy. Leave-one-view-out spans are sensitivity diagnostics, not confidence intervals.
- Old single-face check points reused for training are no longer independent; old error numbers are not directly comparable.
