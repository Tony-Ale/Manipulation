# From ORION to learned manipulation

*October–December 2026*

I started with [one video](Humaniod%20project/pilot_compressed.mp4) of a person lifting a carton and setting it upright inside a container. My first goal was to reproduce that placement with a simulated Unitree G1. Then I wanted to change the object, turn it to a new angle and vary the opening without recording another demonstration.

The G1’s three-fingered hand needed its own way to hold the carton. What it could copy was the motion of the carton itself.

## Turning the demonstration into a baseline

Following [ORION](https://doi.org/10.1007/s10514-026-10253-8), I described the carton’s motion relative to the container. I tracked the carton corners and the rim, then marked when the person grasped, lifted and released the carton. If I moved the container in simulation, the destination moved with it. I could then adapt the recorded path to connect the carton’s new starting position to that destination.

I built a **grasp search** to find opposite faces that the thumb and fingers could reach without hitting the table. Once the planner chose a grasp, it calculated how the wrist had to move to keep the fingertips on those faces as the carton travelled and turned. Inverse kinematics converted that wrist motion into arm joint angles.

This **baseline controller** could carry the carton to the container and still miss the opening. I used [residual reinforcement learning](https://arxiv.org/abs/1812.03201) to let the robot correct the plan as it moved. I trained a neural network with [Proximal Policy Optimisation (PPO)](https://arxiv.org/abs/1707.06347) to adjust seven arm and seven finger joint positions. A successful placement required the robot to let go and leave the object upright, supported and nearly still inside the container for the final second.

## Why the fingers needed control over effort

Moving beyond cartons exposed a limit of the grasp search. A bottle has curved sides, and a mug handle can block the hand. I extended the search to find opposing contact points on the object’s surface. I also gave PPO a description of the shape using an encoder based on [PointNet](https://arxiv.org/abs/1612.00593).

On 50 mixed scenes, the baseline placed **29 objects** and PPO placed **23**. In 23 of PPO’s 27 failures, the hand missed the grasp, dropped the object or let it turn between the fingers. I tried rewarding a steady hold, penalising lost contact and giving more weight to placement. None improved on the original reward in a 20-scene comparison.

I traced the finger commands in the replays. When a finger touched the object before reaching its target angle, the motor kept pushing. PPO could change the pressure only by requesting a different angle.

I separated closing the hand from holding the object. The **acquisition head** adjusted finger positions until the pads made contact. PPO could then adjust motor effort directly. I drew on [FRoGGeR](https://pculbertson.github.io/assets/pdf/li2023a.pdf) to check reach and collisions, [SpringGrasp](https://roboticsproceedings.org/rss20/p042.html) to check contact as the fingers closed and [Grasp to Act](https://arxiv.org/abs/2602.20466) to reward a secure hold using fingertip loads.

## Keeping a reliable grip as the arm learned

Drawing on [Rajeswaran and colleagues’ work on learning from demonstrations](https://www.roboticsproceedings.org/rss14/p49.html), I trained a network to predict finger effort from examples recorded by the baseline.

The robot lifted **50/50 objects** after grip training. When I trained the arm and grip together, pickups fell to **44/50**. I kept the arm movements from joint training and restored the grip network that had lifted all 50. The robot recovered every pickup, yet placed only **37/50** objects.

That result led to the **grip reference** I use today. I froze the network’s weights to preserve what it had learned. It still predicts the effort needed at each step from the current hand and object state. PPO learns how much to add or subtract at each joint.

## Separating pickup from placement

Mugs made the gap between pickup and placement easy to see. The robot lifted all 12 mugs and placed four. Some tipped as the fingers opened, so I added a **release head** to adjust opening effort at the scheduled release. The robot placed five.

Other failures began before release. In one replay, the arm fell 7.4 cm short of the planned wrist position. The grasp worked at pickup but made the destination hard to reach. I kept the policy and grasps fixed and added **placement search** to find a reachable position and angle inside the container. Placements rose to **8/12**.

The mug results gave me a reason to plan pickup and release together. To reduce the time spent fitting grasps, I had already trained a **grasp generator** inspired by [UniDexGrasp](https://arxiv.org/abs/2303.00938). I changed it from proposing one grasp to proposing four, each paired with a release pose. A learned ranker ordered the pairs, and the planner took the first one it could reach. On cartons, bottles, prisms and mugs with ±10% size variation, this controller placed **92/100** objects.

## Learning to clear the rim

I widened the size range to ±20% and replaced cartons and mugs with cups and L-blocks. Five blocks barely left the table. PPO was asking the fingers to close while the motor controller was pulling unloaded fingers back. I fixed the opposing commands and replayed those five pickups. Four ended in successful placements.

Prisms exposed a different problem. With placement search off, the robot relied on the generator’s release pose. It lifted all 25 prisms, but each touched a wall before release. Only **5/25** placements succeeded. When I repeated the same pickups and shifted the arm’s target towards the centre of the opening, the robot placed **16/25**.

I gave PPO a **placement head** with two outputs so it could shift the target horizontally during the carry and descent. Following [Ng, Harada and Russell’s work on reward shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf), I rewarded progress as the object moved inside, gained support and settled after release.

The wrist could reach its target while a prism still caught the rim. I used the way the object sat in the hand at lift-off to guide the arm by the object’s centre and planned tilt. With a fixed starting angle and opening, the controller placed **90/100** objects, including **24/25 prisms**.

## What changed when I rotated the objects

Rotating a bottle barely changes where the fingers land. Rotating an L-block can leave a finger closing on empty space. When I varied both the starting angle and the opening, a generator trained on the new scenes placed **37/100** objects at 50k. I returned to analytical grasp search so the planner could check each pad against the actual surface.

To isolate placement from the need to turn an object to fit, I sampled openings that left at least 5 mm on each side when the object was centred at its planned descent angle. The robot still had to align it.

Even a small shift in the hand could use up that clearance. I measured how far the object moved and turned relative to the hand after lift-off. I used its current position in the hand to predict the gaps to all four walls at rim entry and release. PPO could now adjust the carry before the object reached the rim. During descent, overhang drew a larger penalty as the object approached the opening.

By then, two branches of the policy were correcting the arm. I tested whether a single branch could handle all the corrections and measured the contribution of each placement and grip component in separate training runs.

| Controller at 100,000 steps | Placements on the same 100 scenes |
|---|---:|
| Full controller | 79 |
| Without predicted rim clearance | 54 |
| Without the placement head | 44 |
| Without the frozen grip reference | 46 |
| With one actor branch instead of two | 75 |

I kept the grip reference, clearance estimates and placement head. I chose the single branch because it used about a third fewer trainable parameters at a cost of four placements in this comparison.

The planner already checked surface geometry, so I tested whether the networks needed it too. At 50,000 steps, removing the actor’s surface encoder raised the score from **63 to 70**. Removing the grip reference’s encoder kept it at **70**.

## Bringing the grip and the object’s motion together

That last controller placed just **13/25 L-blocks**. In one grasp the thumb lay flat against the block while an opposing finger barely caught an edge. Even a firm pinch at one end left the block free to pivot. I revised the search to check how much of each pad the surface supported. Among distinct grips with good support, the ranker favours a pinch that passes close to the object’s centre of mass.

With the new grasps, I collected 128 baseline pickups in which the object stayed in the hand until release. I trained the grip reference on 96 and used 32 to select its weights. The resulting controller placed **76/100** objects.

At that point, PPO made two separate corrections to the grip. One used the actor’s view of the task and the other used movement in the hand. Neither saw the effort the reference had already requested. I combined all three inputs in one **grip correction network**. It could now learn how much to change each finger’s effort given both the current squeeze and the object’s response.

I kept the frozen reference and trained a fresh PPO policy. At **50,176 steps**, the [released controller](runs/production) placed **78/100** objects on the [same validation scenes](runs/production/evaluations/summary.csv).

| Bottle | Cup | Triangular prism | L-block | Total |
|---:|---:|---:|---:|---:|
| 21/25 | 19/25 | 21/25 | 17/25 | **78/100** |

The [controller diagram](README.md#how-the-controller-works) shows how the plan, grip reference and learned corrections work together. [Replay both controllers](README.md#replay-a-controller) on seed `97003` to follow a prism from pickup to release.
