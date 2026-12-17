# From ORION to learned manipulation

*October–December 2026*

I started with [one video](Humaniod%20project/pilot_compressed.mp4) of a person placing a carton upright inside a container. I wanted a simulated Unitree G1 to do the same with bottles, cups, prisms and L-blocks, even when I changed their size, starting angle and the width of the opening.

## From a video to a baseline controller

The G1 needed a grasp suited to its three-fingered hand. What it could copy from the video was the motion of the carton itself.

I tracked the carton’s corners and marked the grasp, lift and release. Following [ORION](https://doi.org/10.1007/s10514-026-10253-8), I defined the destination relative to the container. When I moved the container in simulation, the [planner](controller/warp.py) adapted the recorded path to reach it.

I built an **analytical grasp search** to find opposing surfaces the fingers could reach without hitting the table. The grasp determined where the hand had to be as the carton moved. Inverse kinematics converted that motion into arm joint angles. The **baseline controller** calculated grip effort from fingertip contact and the load on the hand.

## Learning to pick up and hold an object

A finger that missed its intended contact could cost the robot the entire pickup. I used [residual reinforcement learning](https://arxiv.org/abs/1812.03201) to correct the plan as the robot moved. My first neural network, trained with [Proximal Policy Optimisation (PPO)](https://arxiv.org/abs/1707.06347), adjusted arm and finger joint positions.

Across 50 scenes, the baseline placed **29 objects** and PPO placed **23**. In 23 of PPO’s 27 failures, the hand missed the grasp, dropped the object or let it turn. Changing the contact and placement rewards brought little improvement.

When I traced the commands, I saw fingers touch the object before reaching their target angles. The motors kept pushing. PPO could only change the pressure by requesting a different angle.

I gave the network two sets of outputs, called heads. The **acquisition head** adjusted finger positions until all three pads touched or the closing interval ended. The **grip head** then controlled motor effort directly.

I drew on [FRoGGeR](https://pculbertson.github.io/assets/pdf/li2023a.pdf) for reach and collision checks, [SpringGrasp](https://roboticsproceedings.org/rss20/p042.html) for contact during closure and [Grasp to Act](https://arxiv.org/abs/2602.20466) for rewarding a secure hold using fingertip loads.

## Preserving a reliable grip

Following [Rajeswaran and colleagues’ work on learning from demonstrations](https://www.roboticsproceedings.org/rss14/p49.html), I trained a network to predict the baseline’s finger efforts. The robot lifted **50/50 objects**. Training the arm and grip together reduced that to **44/50**.

I kept the learned arm corrections and restored the grip network trained on baseline examples. The robot recovered all 50 pickups.

That led me to freeze the grip network’s weights. This **grip reference** still predicts effort from the current hand and object state. PPO learns how much to add or subtract at each joint.

## Getting the object through the opening

Of those 50 pickups, only 37 ended in successful placements. The gap was clearest on mugs. The robot lifted all 12 and placed four. Some tipped as the fingers opened, so I added a **release head** to adjust opening effort. Placements rose to five.

In one replay, the arm fell 7.4 cm short of its target at release. I kept the policy and grasps fixed and tried **placement search** to find a reachable position and angle inside the container. The robot placed **8/12** mugs.

I then tested how much a correction during transport could help. With placement search off, the robot lifted all 25 prisms but placed only **five**. I repeated the pickups and shifted the target towards the centre of the opening. Placements rose to **16/25**.

I kept placement search off and gave PPO a **placement head** to shift the target horizontally during carry and descent. The [arm solver](controller/planned_tilt.py) uses the grasp at lift-off to track the object’s centre and planned tilt. I used [reward shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) to reward progress as the object entered the container, gained support and settled.

## What changed when I rotated the objects

To speed up planning, I had experimented with a grasp generator inspired by [UniDexGrasp](https://arxiv.org/abs/2303.00938). It proposed a grasp and release pose together. When I began varying the starting angle and container opening, I retrained the generator on the new task. The controller placed **37/100** objects at 50,000 steps.

Rotating a bottle barely changes where the fingers land. Rotating an L-block can leave a finger closing on empty space. I returned to analytical grasp search so the planner could check each pad against the actual surface.

I varied the opening while allowing at least 5 mm on each side of a centred object at its planned descent angle. A small shift in the hand could use up that clearance. To help PPO adjust early, I used the way the object sat in the hand to predict the gaps at rim entry and release. The placement head sees the tighter limit on each side. The penalty for overhang increases as the object approaches the rim.

## Which parts of the controller mattered?

Two branches of the policy network, or **actor**, now contributed to each arm correction. To see what I could simplify, I changed one component at a time and evaluated each policy on the same 100 scenes.

| Controller at 100,000 steps | Successful placements |
|---|---:|
| Full controller | 79 |
| Without predicted rim clearance | 54 |
| Without the placement head | 44 |
| Without the frozen grip reference | 46 |
| With one actor branch instead of two | 75 |

I kept the grip reference, clearance estimates and placement head. I chose the single branch because it used about a third fewer trainable parameters at a cost of four placements in this comparison.

The planner already checked surface geometry, so I tested whether the networks needed [PointNet](https://arxiv.org/abs/1612.00593)-style encoders too. At 50,000 steps, removing the actor’s encoder raised the score from **63 to 70**. Removing the grip reference’s encoder kept it at **70**. I left both out.

## Choosing a balanced grasp

That controller placed only **13/25 L-blocks**. In one grasp, the thumb sat flat against the block while an opposing finger barely caught an edge. Even a firm pinch near one end left the block free to pivot.

I revised the [grasp search](controller/grasp_search.py) to measure how much of each pad rests on a solid surface. Among distinct, well-supported grasps, the **ranker** favours a pinch close to the object’s centre of mass. The planner checks up to four approaches and takes the first feasible one.

## Adjusting grip as the object moves

With the revised grasps, I collected 128 baseline pickups in which the object stayed in the hand until release. I trained the grip reference on 96 and used 32 to select its weights. The controller placed **76/100** objects.

PPO made separate grip corrections based on the task and on movement in the hand. Neither correction accounted for how hard the reference was already asking the fingers to squeeze.

I combined those inputs in one [grip correction network](rl/seated_policy.py). It uses the actor’s view of the task, the seven reference efforts and the object’s shift and rotation in the hand since lift-off. PPO can now adjust each finger joint’s effort in response to how the object moves under the current grip.

## The production controller

The [baseline and learned controller](README.md#how-the-controller-works) share the same analytical grasp search and motion plan. One PPO actor updates the commands every 50 ms. The arm head corrects joint positions and the placement head shifts the target from lift-off to release. The acquisition, grip and release heads take turns controlling the fingers. All five heads share one reward.

I trained a fresh policy with the frozen grip reference. Every 50,000 steps, I evaluated it on the same 100 scenes with varied starting poses, container openings and object sizes (up to ±20%). Success required the released object to remain upright, supported and nearly still inside the container for the final second.

The policy placed **78/100** objects at 50,176 steps. I continued training to 500,736 steps and selected the [300,032-step checkpoint](runs/production), which achieved the [highest validation score](runs/production/evaluations/summary.csv) of **86/100**.

| Bottle | Cup | Triangular prism | L-block | Total |
|---:|---:|---:|---:|---:|
| 19/25 | 25/25 | 21/25 | 21/25 | **86/100** |

[Replay both controllers](README.md#replay-a-controller) on seed `97003` to follow the same prism from pickup to release.
