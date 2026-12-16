# How the baseline adapts ORION

In the [video](Humaniod%20project/pilot_compressed.mp4), a person sets a carton inside a container. Move the container in simulation and the robot needs a new destination. The key idea from [ORION](https://doi.org/10.1007/s10514-026-10253-8) is to describe the goal relative to the container, then adapt the demonstrated motion to reach it.

## From video to robot motion

| Step | ORION with colour video | Unitree G1 baseline |
|---|---|---|
| Recover the motion | Vision models estimate how objects move through the video. | [Tracked corners](controller/demonstration/tracking/README.md) and measured dimensions give the carton’s position and orientation in 324 frames. The exporter interpolates the other 127. |
| Identify the goal | Contact graphs describe which objects touch at the start and end. | Five [keyframes](controller/demonstration/graphs/README.md) describe the task. The first and last graphs define the contacts to match. The carton’s final pose relative to the container gives the destination. |
| Adapt the path | The recorded path changes to connect the new start and goal. | The [planner](controller/warp.py) applies ORION’s translation and rotation methods to the centre of the object’s base. This lets objects of different heights share the same path. |
| Choose a grasp | Object shape and pose guide grasp selection. | [Grasp search](controller/grasp_search.py) checks finger support and balance. The planner tries up to four approaches and takes the first feasible one. |
| Move the hand | The grasp and object path determine the hand motion. The demonstration provides the timing. | At lift-off, the [arm solver](controller/planned_tilt.py) uses the object’s position and orientation in the hand to track its planned centre and tilt. |

## What PPO adds

Both controllers start with the same grasp search and motion plan. The baseline calculates grip effort from finger contact and the load it needs to support. The learned controller uses a frozen network trained on those efforts and adjusts its commands every 50 ms.

| During the task | Learned correction |
|---|---|
| Reach and pickup | Adjust arm and finger positions to bring the pads into contact. |
| Carry | Adjust the predicted grip effort as the object shifts or rotates in the hand. |
| Placement | Shift the target horizontally using the current and predicted gaps to the rim. |
| Release | Adjust how much effort the fingers use to open at the scheduled time. |

[Replay both controllers](README.md#replay-a-controller) · [Read the research story](FROM_ORION_TO_LEARNED_MANIPULATION.md)
