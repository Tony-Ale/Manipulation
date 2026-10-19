# Stage 4 final review

## Verification

- All 80 project tests pass, including 14 Stage 4 cases. Tests cover known planar
  and nonplanar poses, deterministic outlier rejection, distant planar ambiguity,
  transform inversion, temporal gaps/jumps, smoothing gaps, camera validation,
  source fingerprint rejection and complete synthetic video export.
- The final movie was decoded completely: 451 frames at 1460 x 812 pixels.
  The original 811-row crop is padded, not silently cropped by the encoder.
- The full-clip contact sheet and 12 additional selected views in
  `../motion_review/` were visually inspected across rest, lift, transport,
  lowering and release. Yellow projected carton corners align with visible
  edges in the reviewed valid frames. Predicted hidden edges are explicitly
  labelled; no carton pose is drawn for missing/rejected frames.
- The final isometric trajectory image was inspected. Four coloured segments
  carry source-time labels; gaps are not connected. Camera-frame axis directions
  and the model-scale bar are labelled. This is not a calibrated world view.
- SHA-256 checks confirm that the final run matches its source video, verified
  Stage 3 observations, annotations, selected camera and reference hypothesis.
  Existing Stage 2/3 files and the original videos were not edited.

## Results and limits

324/451 frames have diagnostic poses, in four segments. The other 127 have fewer
than four usable carton observations. No observed points were rejected as outliers
in the selected pilot run. All 22 alternative cameras produced usable estimates
for the nominally valid frames; no sensitivity failures were hidden.

Reserved image checks: 20/20 usable, projection RMS 4.68455 px, maximum 9.60286 px.
This measures 2D agreement with approximate development labels, not 3D accuracy.

Maximum camera-frame centre separation across the 23-camera ensemble is
83.36 mm. It is a sensitivity span, not a confidence interval or measured error.

The approximate container frame predicts median lowest-corner support offsets
of +17.94 mm initially and +23.40 mm after placement. These inconsistencies were
not corrected by forcing contact. Their cause is not isolated between camera,
carton pose, container geometry and visually inferred support.

The code and diagnostic run are complete. **Metric trajectory acceptance,
continuous motion recovery through the gaps, a trustworthy container/world frame,
and robot-ready execution remain unestablished.** Earlier `diagnostic_initial`
and `review_initial` directories are development runs; use this `final` directory.
