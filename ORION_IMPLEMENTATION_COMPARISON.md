# From ORION to the baseline controller

In the [demonstration](Humaniod%20project/pilot_compressed.mp4), a person sets a carton inside a container. If the container moves, the destination moves with it. I adapted [ORION’s method for colour video](https://doi.org/10.1007/s10514-026-10253-8) to reproduce that motion with a simulated Unitree G1 and its three-fingered hand.

| Step | ORION with colour video | This project |
|---|---|---|
| Recover the motion | Vision models identify the objects and estimate their positions and angles throughout the video. | I measured the carton and container, marked corners and labelled grasp and release. Tracking gave usable carton poses in 324 of 451 frames. I estimated the missing poses from the motion on either side. [Reconstruction steps](README.md#how-to-reproduce-the-baseline) |
| Identify the goal | ORION records which objects touch in the first and last frames. It matches those relationships to the robot’s surroundings. | The [baseline](controller/baseline.py) checks the starting contacts in simulation. It uses the carton’s final position and angle relative to the container to set the destination. |
| Adapt the path | ORION adjusts the recorded motion to connect the new start and goal. | I applied the paper’s [path calculations](controller/warp.py) to the centre of the object’s base so the same motion works for objects of different heights. |
| Choose a grasp | The robot uses the estimated shape and pose to choose a grip. | [Grasp search](controller/grasp_search.py) looks for opposing surfaces that support the finger pads. The planner checks up to four approaches in order of preference. |
| Move the hand | ORION combines the grasp and object path to guide the arm and time the gripper commands. | The G1 closes its fingers, adjusts their effort as they make contact and follows the planned motion. During the carry, [inverse kinematics](controller/planned_tilt.py) tracks the object’s centre and tilt. The hand opens and withdraws at release. |

## What the learned controller adds

The baseline and the learned controller share the same grasp search and planned motion. I trained one policy with Proximal Policy Optimization (PPO) to correct that motion as the scene unfolds.

| Stage | What PPO can change |
|---|---|
| Pickup | Adjust the arm and finger positions to bring the pads into contact. |
| Carry | Add to or subtract from the grip effort predicted by a network trained on baseline commands. |
| Placement | Shift the arm’s target horizontally using the estimated gaps between the object and the four sides of the opening. |
| Release | Adjust how much effort the finger motors use to open the hand. |

The [README](README.md#replay-a-controller) explains how to replay both controllers. The [research write-up](FROM_ORION_TO_LEARNED_MANIPULATION.md) explains why I added each correction and how it affected placement.
