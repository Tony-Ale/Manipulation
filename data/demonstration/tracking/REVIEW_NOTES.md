# Final visual and software review

This is the selected Stage 3 output. Its backend is `../lk_aligned/`.

- All 451 encoded frames were decoded successfully and checked for the expected
  960 x 812 dimensions. One black bottom row preserves the 960 x 811 crop.
- The 12-frame full-clip contact sheet was visually inspected, followed by 22
  denser motion-review samples in `../final_motion_audit/`, covering lift,
  transport and lowering. Their headings refer to the review movie's CFR clock;
  the embedded overlay and observations JSON show original source timestamps.
- Visible accepted corner tracks align with the carton in these samples. Blur,
  hand occlusion and rim occlusion remain missing observations. The four bottom/
  top-face points are not claimed visible throughout the complete motion.
- A and D are usable in 408/451 frames. At least four carton points are usable
  in 324/451 frames; noncoplanar carton corners are available in 260/451 frames.
  These are coverage counts, not guarantees of successful pose recovery.
- All 20 reserved approximate visual checks are usable: 3.28195 px RMS and
  6.51625 px maximum disagreement at original image resolution. Coordinates were
  not moved onto predictions. The frame IDs were corrected using saved source
  timestamps after discovering the seeking inconsistency.
- All 66 project tests pass, including 16 Stage 3 cases. Coverage includes
  coordinate transforms, source fingerprints, annotation separation, missing-data
  handling, explicit reseeding, VFR extraction, timestamp mismatch rejection,
  synthetic translation and complete even/odd-height video exports.

No near-zero physical error, accepted calibration, continuous 3D trajectory, or
successful full-video CoTracker result is claimed. The implementation is complete
for the agreed Stage 3 2D-observation scope, with the remaining data gaps exposed.
