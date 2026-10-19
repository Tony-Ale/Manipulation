# Stage 5 verification

- Full regression suite: **105 passed** (`.venv/Scripts/python -m pytest -q`).
- Stage 5 tests: **25 passed**, including a real synthetic-video encode/decode
  round-trip and deterministic reconstruction using the saved pilot inputs.
- Completed pilot: five graphs, nine phases, 451 frames; 324 provisional poses,
  127 missing poses, four disconnected valid runs. No poses interpolated.
- Review video: all 451 encoded frames decoded successfully at 1500 x 812.
- Inspected `graph_sequence.png`, `keyframe_0357.jpg` and `grasp_annotation.png`.
  Text is readable; frame 357 shows the held carton inside the container while
  explicitly reporting its missing pose. The surface cue marks the thumb area,
  not a falsely reconstructed fingertip contact.
- Saved `plan.json` passes the final graph validator. All input file hashes in
  its provenance still match their source files. No Stage 2/3/4 inputs changed.
- Object-relative surface cue: approximately [93.43, 89.00, 16.66] mm in the
  Stage 4 carton frame. All eight 15-pixel perturbations intersect the assumed
  face; largest local displacement is 5.58 mm. **This is not measured accuracy**
  and excludes camera, pose, face and hidden-contact uncertainty.
- The first CLI attempt caught a relative video-path issue in the copied Stage 3
  annotations before creating output. The builder now resolves the original
  annotation file and verifies it against Stage 4's recorded hash.

Stage 5 representation is complete. Metric calibration remains unaccepted;
support geometry, motion gaps, opposing finger contact, gripper orientation and
robot-frame alignment remain unresolved. No Stage 6 retargeting or robot execution
was performed, and none is implied by the successful graph validation.
