# Historical controller: planning to actuator commands

For the current implementation, see [Production controller](docs/production_controller.md).

This describes the **experimental setup that achieved 35/50**, using the existing grasp selector and residual PPO checkpoint. Both policies were frozen during that evaluation. Production has not been changed to this setup.

The result belongs to the complete system below, not PPO alone. The unchanged baseline scored 25/50 on the same scenes.

## The complete flow

```text
Reviewed demonstration + current simulated scene
    → transfer the demonstrated object movement
    → generate analytical grasp proposals and reachable approaches
    → learned grasp selection
    → check placement yaw and plan opening/withdrawal timing
    → baseline arm and finger commands
    → residual PPO corrections
    → convert to native actuator targets
    → simulate movement and contacts
    → observe, measure reward and repeat until the episode ends
```

There are **two learned policies**: a grasp selector and a residual execution controller. The other stages are programmed geometry, optimization or feedback control.

## 1. Read the demonstration and scene

The controller loads reviewed object poses, timestamps, contact graphs and grasp/lift/release events. It uses the first and last keyframes as the task boundaries. Vision reconstruction runs upstream; it is not repeated during each episode. The current reference is explicitly marked provisional, not metrically validated.

The simulator supplies current robot/object poses and actual contacts. The initial contact graph must match the demonstration's known starting relations. Known object identities establish correspondence; the controller does not recognize an unfamiliar task from video at runtime.

**Why:** reuse the demonstration while adapting its movement to the current scene. The internal name `carton` also represents the other manipulated shapes.

## 2. Transfer the demonstrated movement

The controller expresses the demonstration relative to the destination, accounts for object dimensions through bottom-centre coordinates, and warps translation and rotation to the current start and destination poses.

Acquisition is separated from carrying: first establish a grasp at the observed object, then follow the transferred carrying motion. The grasp's object-to-hand transform converts the planned object movement into wrist targets.

**Why:** avoid treating movement before a secure grasp as carrying. This follows the ORION-style correspondence/warp pipeline; the G1 grasp and contact controller are adaptations.

## 3. Generate analytical grasp proposals

The planner reads native hand joint ranges and collision geometry to obtain finger opening/closing postures and inner-pad surfaces. It samples object surface pairs and wrist/thumb postures, shortlists them geometrically, and uses IK plus local pad fitting.

Forward-kinematics/contact-distance sweeps estimate first-touch postures, three-finger coverage, inner-face orientation, contact centring, opposition and interference. **Candidates are not each tested through a simulated pickup.**

Your finger-pose and three-finger conditions guide ranking. Approximate candidates can remain available for PPO correction; they are not all hard planning rejection rules. Below-centre-of-mass contact is recorded, not rejected. Native joint bounds and a feasible open-hand approach remain required.

**Why:** supply useful proposals cheaply without object-specific grasp templates. A finite search can still fail; it cannot guarantee a successful grasp.

## 4. Plan the approach

For each considered grasp, the planner seeks an open-hand path through its pregrasp to the accepted arm posture. It tries a direct connection first, then seeded RRT-Connect if needed, with sampled collision checks and path shortcutting. Startup contact recovery uses constrained IK.

The baseline accepts the first reachable ranked proposal and retains alternatives. The experimental selector uses up to three original feasible proposals.

**Why:** a geometrically attractive contact pose is useless if the robot cannot reach it. These checks cover the approach, not the complete manipulation.

## 5. Select a grasp with PPO

One shared learned scorer evaluates each proposal using scene features and the proposal's wrist transform, finger postures and geometric quality. Invalid plans are excluded. If any proposal satisfies the existing three-inner-pad constraints, selection prefers that subset; otherwise feasible approximate proposals remain eligible.

Evaluation selects the highest-scoring eligible proposal. This policy **chooses a generated grasp**; it does not directly generate finger joint commands. Its training reward was complete manipulation success with the residual executor frozen.

The selected lean setup disables the additional surface-refinement search. There is no runtime seed/outcome lookup or object-category grasp template.

## 6. Check placement and release geometry

**Placement:** check the existing five yaw samples—rotation around the container's vertical axis—for full-object containment, native IK reachability and endpoint obstacle overlap. Choose the smallest sampled yaw change that passes; retain the original plan if none passes. Position, height and tilt stay unchanged. Existing trajectory warping updates the carrying movement.

**Release timing:** on private geometry state, compare opening/withdrawal sweeps and select the delay with least predicted interference, breaking ties toward earlier withdrawal. This is geometric checking, **not a dynamics rehearsal**.

**Why:** accommodate the selected grasp at the destination and reduce interference during opening. Endpoint and sampled-sweep checks do not certify a collision-free full execution.

## 7. Build nominal arm commands with IK

At each baseline tick, measured-state IK tracks the next wrist target while considering posture, native joint bounds, applicable collision constraints and configured joint-waypoint spacing. Carrying uses arm-only IK; release coordinates arm and fingers.

If the primary QP solver fails, the controller checks feasibility and may solve the **same constrained problem** with its recovery solver. It does not relax constraints to fabricate a command. Arm targets also receive model-derived gravity/Coriolis compensation through the native servo gains.

**Why:** convert Cartesian wrist movement into executable joint targets while preserving the robot model's properties.

## 8. Establish the grasp before lifting

The acquisition controller smoothly closes toward predicted touch postures. Fingers that contact the object pause around their compensated measured positions while the others continue closing.

Once all three valid inner faces touch, a force-allocation optimization balances the object's weight under contact friction and native effort limits. It maximizes the weakest finger's normal preload, stores the resulting effort, then ramps it up gradually.

Before permitting nominal lifting, it requires:

- Three positively loaded inner faces and non-collinear contact centres.
- No underside support; feasible measured force capacity.
- Acceptable object tilt and relative motion, sustained for the hold interval.

Below-centre-of-mass height is **not** a rejection condition. Planning pad-angle tolerances and runtime native inner-face checks are different checks.

If acquisition is unverified, the baseline source clock waits at lift-off. The physical episode clock keeps advancing. Once verified, `ready` stays latched; later slipping does not automatically restart acquisition.

**Why:** separate touching, loading and lifting instead of lifting an unestablished grasp.

## 9. Maintain nominal grip effort

The stored preload is programmed nominal control, not learned effort. The experimental controller recomputes current contact-normal directions and retains posture-restoring effort outside those directions, so posture control does not oppose squeezing. It adds native compensation, converts the desired effort into servo targets and preserves native damping and bounds.

This feedback refreshes throughout grasping/carrying. **The preload itself is not continuously re-optimized**, and this is not exact measured-force tracking or automatic slip recovery.

**Why:** diagnostics showed that fixed-reference posture control could weaken grasp loading. This programmed correction was active in the 35/50 evaluation; its contribution was not isolated from the combined setup.

## 10. Observe and apply residual PPO

The execution policy receives numerical task/robot state, nominal commands, geometry and acquisition feedback. Its PointNet-style encoder maps surface points to a pooled embedding, concatenated with numerical state. The verified checkpoint uses 203 state values plus a 64-value geometry embedding; observation and reward normalization are off.

The actor emits **14 normalized corrections**: seven arm values and seven finger values. The critic estimates return during learning; it does not command the robot.

| Output | Meaning |
|---|---|
| Arm, throughout | Correct native joint-position targets. |
| Fingers, before verified acquisition | Correct finger-position targets using a separate learned position head. |
| Fingers, after verified acquisition | Correct nominal finger effort: preload during holding, release targets during opening. |

Only one finger head is used at a time, so the output remains 14 values. The programmed readiness switch also selects phase-appropriate exploration scaling during training. The environment holds that action interpretation until the next PPO decision. Readiness stays true through release; there is no automatic switch back after a slip.

**Why switch:** positions were intended to support contact placement; effort was intended to support loading after contact. This is a design choice, not a PPO requirement, and the combined score does not isolate its benefit over effort-only control.

## 11. Form the final actuator command

```text
Next nominal arm target + acquisition/release finger target
    → clip PPO action to [-1, 1]
    → map position corrections toward native position bounds
      OR map finger-effort corrections toward achievable native effort bounds
    → convert requested finger effort back to native position-servo targets
    → validate/clip actuator targets
    → MuJoCo actuators and native physics
```

The mapping is state-dependent; it is **not simply adding raw PPO numbers as radians or torque**. Zero residual preserves the nominal command. Positive and negative corrections use their respective remaining native headroom.

During feedback refresh, the controller updates the nominal finger command **first**, then reapplies the held PPO correction. Preload therefore does not overwrite PPO. Native damping and force limits act during simulation. Bounds do not guarantee collision-free residual movement; PPO can modify a nominal target after IK.

Verified timing: physics **500 Hz**, baseline **100 Hz**, PPO **20 Hz**. One PPO action is held across five baseline ticks while feedback can update at physics rate.

## 12. Open, withdraw and finish

At the demonstration-derived release phase, nominal preload control gives way to the release sequence. It starts from the applied arm target and measured fingers, smoothly opens toward the grasp's opening posture, and moves toward a clearance pose calculated from hand geometry, object top and container rim. Measured-state collision IK coordinates both motions using the selected delay.

PPO corrections still apply afterwards. PPO does not choose the release start, nominal timing relationship or clearance strategy.

After physics, actual state/contacts provide the next observation, reward and placement-stability measurement. Reward includes terminal success, progress shaping, unwanted hand contact, grasp quality/contact loss and post-acquisition slip terms; it trains policies, not the programmed stages above.

The verified task deadline is **22 seconds / 440 PPO decisions**. Success requires the unchanged final contact graph and sustained physical placement, including containment, support, release, orientation and motion checks. Stability resets when placement conditions fail. Planning failures remain failures; physical IK infeasibility can end an episode early. Invalid numerical physics is an error, not a scored success.

## Production versus the verified experiment

| Component | Production default | Verified 35/50 setup |
|---|---|---|
| Grasp choice | Analytical ranking | Frozen learned selector plus native-compliance preference |
| Finger residual | Effort throughout | Position before readiness; effort afterwards |
| Nominal preload | Touch-reference servo control | Projected posture/preload control |
| Acquisition feedback | Physics-rate refresh before readiness | Refresh throughout grasp/carry |
| Placement yaw | Original transferred goal | Geometry/IK endpoint yaw selection |
| Release | Geometric timing selection and measured-state IK | Same mechanism, recomputed for the selected plan |

The checkpoint used for residual execution was the phase-control 25k snapshot, **continued from earlier training**, not a fresh 25k policy. Its existing learned weights and the selector's weights were unchanged during the 35/50 evaluation. This is a development-set result, not proof of unseen-object generalization or of PPO learning the complete grasp/release strategy.

## Code map

| Responsibility | Source |
|---|---|
| Demonstration preparation | [demonstration/pipeline.py](controller/demonstration/pipeline.py) |
| Correspondence, warp, nominal phases and lift gate | [pipeline.py](controller/pipeline.py), [warp.py](controller/warp.py) |
| Grasp geometry, contact prediction and pad tests | [grasp.py](controller/grasp.py), [grasp_contacts.py](controller/grasp_contacts.py), [finger_pads.py](controller/finger_pads.py) |
| Approach, IK and collision constraints | [reaching.py](controller/reaching.py), [ik.py](controller/ik.py), [collisions.py](controller/collisions.py) |
| Acquisition, preload and verification | [acquisition.py](controller/acquisition.py) |
| Release timing and execution | [grasp_posture.py](controller/grasp_posture.py), [release.py](controller/release.py) |
| Residual mapping, observations, encoding, reward and stepping | [actions.py](rl/actions.py), [observations.py](rl/observations.py), [features.py](rl/features.py), [reward.py](rl/reward.py), [env.py](rl/env.py), [scene.py](environment/scene.py) |
| Experimental composition and learned selector | [lean_candidate.py](outputs/learned_grasp_choice_20261030/lean_candidate.py), [study.py](outputs/learned_grasp_choice_20261030/study.py), [policy.py](outputs/learned_grasp_choice_20261030/policy.py), [lazy_refinement.py](outputs/learned_grasp_choice_20261030/lazy_refinement.py) |
| Experimental force and placement corrections | [contact_preload.py](outputs/learned_grasp_choice_20261030/contact_preload.py), [force_preload.py](outputs/learned_grasp_choice_20261030/force_preload.py), [yaw_placement.py](outputs/learned_grasp_choice_20261030/yaw_placement.py) |
| Experimental phase heads and held-action mapping | [policy.py](outputs/phase_control_20261030/policy.py), [interface.py](outputs/phase_control_20261030/interface.py), [held_phase.py](outputs/phase_control_20261030/held_phase.py) |
| Experimental acquisition inputs and reward adaptation | [acquisition features](outputs/acquisition_learning_20261029/features.py), [grasp-signal study](outputs/grasp_signal_20261029/study.py) |

Controller numerical settings live in `configs/controller.yaml`; physics/timing/model settings in `configs/environment.yaml`; PPO, observations and reward settings in `configs/rl.yaml`. The verified experiment uses its saved settings/checkpoints, not necessarily today's YAML values.
