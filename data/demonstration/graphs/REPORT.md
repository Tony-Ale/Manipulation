# Stage 5: OOG manipulation plan

Built 5 graphs and 9 timeline phases over 451 source frames. 324 diagnostic poses and 127 missing poses are preserved across 4 disconnected valid runs.

Sequence: floor rest -> grasped on floor -> held -> placed while held -> released.

Stage 5 representation is complete, but it is **not ready for robot execution**. Contact transitions remain intervals, hidden support is inferred, and absent poses stay null. The placed-while-held keyframe has no pose; it is not borrowed from a later frame.

Object-relative grasp cue: `provisional_surface_cue`. A manually selected thumb-area pixel is intersected with a hypothesised carton face. This is not a measured contact, opposing finger location, gripper orientation or executable grasp.

The [simulation reference](../reference.json) contains the five graphs. The [graph processing guide](../../../controller/demonstration/graphs/README.md) explains how to regenerate `plan.json` with source hashes, motion intervals and contact evidence. A null contact means the video did not establish whether the surfaces touched.
