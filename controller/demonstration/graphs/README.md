# Evidence-labelled OOG manipulation plan

New exports use contact evidence version 2: the fixed container/floor edge is
explicitly a `static_scene_assumption`, not an observed contact. Only version 2
plans are accepted by the validator. The [simulation reference](../../../data/demonstration/reference.json) contains the five reviewed graphs.

This stage converts the reviewed demonstration into ordinary Python dictionaries
and JSON graphs. It does **not** retarget motion, run a robot, or improve calibration.

From the repository root:

```powershell
python -m controller.demonstration.graphs.run --output outputs/graphs/my_run
python -m pytest tests/test_task_graphs.py -q
```

Use a new output directory each time. Existing runs are protected. `--no-render`
builds the numerical plan from the saved observations and their source hashes.
Rendering the frames requires the original pilot recording.
The [graph report](../../../data/demonstration/graphs/REPORT.md) summarizes the recorded result. Default inputs are `data/demonstration/tracking/`,
`data/demonstration/reconstruction/`, and `data/annotations/keyframes.json`.

## What the graphs mean

Five representative keyframes describe floor rest, grasped on floor, held,
placed while still held, and released. Nine timeline phases include the uncertain
grasp, lift, placement and release windows. Frame numbers are zero-based decoded
source frames, with real source timestamps, not `frame / 30`.

Each graph contains three object nodes (carton, container, floor), one grasp node,
and one point/motion node. The object and grasp nodes are fully connected through
six undirected contact edges. Contact values are `true`, `false`, or `null`
(unknown). Non-null values are visual inferences, not measured physical contact.
The container-floor relationship is a documented static-scene assumption;
hand-container and hand-floor contacts remain unknown.

The point node belongs to the carton and references a 6DoF trajectory interval
between consecutive keyframes. `plan.trajectory` holds each source sample once.
Ranges are inclusive and share endpoints; the final graph references a single
terminal sample, with no outgoing motion. `runs` explicitly splits every missing
pose and upstream segment boundary. No interpolation, smoothing, extrapolation,
or gap bridging is added here. The placed-held keyframe genuinely has a null pose.

For simulation, the reference exporter fills the 127 missing poses using PCHIP
translation and SLERP rotation. The controller then prepares two graphs with
motion in approximate container coordinates, measured at the carton's bottom-face
centre. The starting graph indexes frames 0–450 of `demonstration.poses`; each
run records whether the pose came from image observations or interpolation. The
terminal graph indexes only frame 450.

The carton frame and units use the reconstruction convention: metres, origin A on the top face,
X along the 128 mm edge, Y along the 89 mm edge, Z into the 40 mm carton.
`T_camera_carton` maps carton coordinates to camera coordinates. The container
frame remains approximate; there is no accepted robot/world transform.

## Grasp cue, not an executable grasp

The manually selected thumb-area pixel at source frame 177 is intersected with
the hypothesised front face, Y=89 mm, using the reconstructed pose and its camera calibration.
The result is expressed in carton coordinates. The selected surface assumption
and pixel are visible in `grasp_annotation.png` and preserved in the annotations.
This is an approximate surface cue; actual contact is hidden. Opposing contact
and `T_carton_gripper` remain null. A face miss is reported as unavailable,
never silently clamped. Eight 15-pixel perturbations give a local label-sensitivity
diagnostic, **not an accuracy bound**; camera, pose and face errors are excluded.
The cue is attached to engaged grasp nodes as a candidate, not proof of no slip.

## Relationship to ORION

ORION Sections 4.1–4.2 and Appendix A describe object, grasp, and point nodes;
the RGB point-node feature is an object's 6DoF trajectory. This implementation
adapts that representation to our agreed measured-geometry/manual-label workflow.
It uses measured primitive dimensions rather than reconstructed point clouds or
learned object meshes. Tri-state contacts extend the paper's binary relationship
attributes so missing evidence is not mistaken for a negative observation.
Grasp engagement describes task state, not reconstructed finger joint angles.
This is not a claim to reproduce ORION's open-world perception or full pipeline.

## Outputs and checks

- `plan.json`: graphs, timeline, events, shared trajectory, grasp cue, hashes and blockers.
- `summary.json`, `REPORT.md`: completion status and honest limits.
- `graph_sequence.png`: five graph cards.
- `oog_review.mp4`: all source frames beside the time-aligned graph; transitions explicit.
- `keyframe_review.jpg`, `keyframe_*.jpg`: source-image/keyframe review.
- `grasp_annotation.png`: the manually selected image cue and its assumption.
- `annotations.json`: reviewed keyframe labels.

Input hashes and video identity must agree across stages; event labels and frame
timestamps must match the reviewed sources. Graph validation checks connectivity,
ownership, timeline coverage and preservation of missing poses. Rendering streams
the video once and decodes the finished output to verify it is complete. Review
video is constant-frame-rate; JSON timestamps remain authoritative for timing.
The summary stays incomplete if rendering fails.

Representation completion is not geometry acceptance: calibration, support
consistency, missing trajectories, grasp geometry and robot-frame alignment still
gate execution. The next stage can develop retargeting with these uncertainties
explicit, but must not silently turn this plan into trusted robot commands.
