# ORION vs the current controller

The stage-based engineered controller has been removed. Historical comparison
results remain under `outputs/`; they do not describe the new active runtime.

Source: [ORION paper](https://doi.org/10.1007/s10514-026-10253-8), Section 4,
Algorithms 1–4, Appendix A.2 and Appendix B. The local copy is
[orion.pdf](<Humaniod project/orion.pdf>).

## Follow the implementation

| Stage | ORION | Current code / difference |
| --- | --- | --- |
| Identify objects | VLM object naming/classification | Known carton/container identities supplied in annotations |
| Track objects | RGB: masks, estimated mesh/depth and FoundationPose | Preserved reviewed LK/PnP observations; `demonstration/pipeline.load_observations` |
| Missing observations | Learned perception/tracking | 127 explicitly labelled PCHIP/SLERP estimates; not relabelled measurements |
| Object geometry | Estimated meshes/point clouds | Measured cuboids and native G1 hand meshes |
| Keyframes | RGB permits first/last frames | `select_keyframes` uses first/last; original five annotated graphs remain untouched in source data |
| OOG creation | Object/grasp/trajectory nodes and contact edges | `build_object_graphs` reuses reviewed annotations; no fabricated point clouds |
| Rollout perception | Visual localization/contact inference | `observe_scene` and `generate_live_graph` use privileged MuJoCo state |
| Graph retrieval | Match current contact relations; retrieve successor | `retrieve_graph_pair` matches the two-keyframe RGB plan |
| Correspondence | RGB uses relative object poses | `establish_correspondence` uses known IDs; `find_rollout_boundaries` uses relative poses |
| Different carton sizes | Object geometry/pose correspondence | Bottom-face-centre cuboid frames preserve the observed placement relation; explicit known-geometry adaptation |
| Translation warp | Algorithm 3 | `predict_object_motion → warp`: endpoint direction alignment and distance-ratio scaling |
| Rotation warp | Algorithm 4 | Relative rotations plus SLERP boundary correction, in the paper's multiplication order |
| Zero displacement | Algorithm 3 has undefined zero-chord division | Explicit mathematical residual interpolation for a numerically zero chord; no 5 mm task threshold |
| Grasp selection | RGB geometry heuristic | `sample_grasp_candidates → select_grasp`: complete native collision geometry; wrist/thumb-posture search; predicted contact opposition/centring and IK feasibility. G1 adaptation, not force-closure certification |
| Hand trajectory | RGB applies one object-to-hand transform | `compute_hand_trajectory`; no RGB-D Equation 1 optimizer |
| IK | Robot-specific IK | Mink differential IK with model-owned joint ranges |
| Reaching | Robot-specific primitives, Appendix B | Native-limit RRT-Connect approach against task geometry; continuous acquisition handoff, timed by reviewed demo events |
| Post-release motion | Appendix B says resetting is not necessary; no dexterous withdrawal method specified | No forced return home. G1-specific opening/withdrawal from measured state, geometry-derived clearance and local collision-aware IK; demo tail supplies duration |
| Grip information | Grip node/status added to joint commands | `grip_status → add_grip_information`; native G1 hand range mapping |
| Execution | Deoxys joint impedance | Native MuJoCo position actuators; fixed-base G1, not the paper's real robot |
| Physical result | Final graph plus task satisfaction | Independent containment/support/release/stability measurement after full rollout |
| RL | Not this paper's controller | SB3 residual PPO changes native arm/finger targets; not an ORION method |

## Runtime entry points

- `controller/demonstration/pipeline.py::prepare_demonstration`: Algorithm 1 stages.
- `controller/pipeline.py::prepare_controller`: observation through hand trajectory.
- `controller/pipeline.py::Controller.command`: target → IK → grip → commands.
- `controller/release.py::ReleaseMotion`: G1-specific post-release execution.
- `environment/run.py::run`: shared baseline/PPO execution and viewer.

The implementation retains the original provisional calibration and demonstrated
destination. It does not add a successful lift, replace the goal with the container
centre, weld/teleport the object or terminate because of arbitrary grasp drift.

The G1-specific grasp mapping and reaching primitives are documented adaptations,
not claims of exact paper equivalence. Passing software tests does not establish
physical task success or metric reconstruction accuracy.
