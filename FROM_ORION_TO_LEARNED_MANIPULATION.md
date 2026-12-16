# Learning to pick up, hold and place an object

*October–December 2026*

I started with [one video](Humaniod%20project/pilot_compressed.mp4) of a person setting a carton upright inside a container. Could a simulated Unitree G1 repeat the placement if I moved the carton or the container? Once it could, I wanted to know how much of that demonstration would still work for a bottle, a mug or an L-shaped block.

## From the carton’s motion to the robot’s motion

I borrowed an idea from [ORION](https://doi.org/10.1007/s10514-026-10253-8). I tracked how the carton moved relative to the container and marked when the person picked it up and let go. When I moved the container in simulation, the carton’s destination moved with it. The planner adapted the recorded path to connect the new start and finish.

The video gave me the carton’s path, but the robot had three fingers and needed its own way to hold it. I built a **grasp search** that tried the thumb on one face and the other fingers on the opposite face. It checked whether the hand could span the carton and whether the arm could reach it without hitting the table. Once the planner chose a grip, it could work out where the wrist had to go. As the carton turned, for example, the wrist moved around it to keep the fingertips on the same faces. Inverse kinematics worked out the arm joint angles for each step.

This **carton baseline** could complete the carry and still leave the carton outside the container. Following [residual reinforcement learning](https://arxiv.org/abs/1812.03201), I trained a neural network to correct the baseline’s seven arm and seven finger joint targets. I used [Proximal Policy Optimization (PPO)](https://arxiv.org/abs/1707.06347) to learn those corrections from simulated attempts.

A placement counted once the hand had let go and the carton stayed upright, supported inside the container and nearly still for a full second. On 500 held-out carton scenes, **joint-position PPO placed 445 cartons**. The baseline placed **235**.

## Why objects slipped

A bottle has no flat faces to pinch, and a mug handle can obstruct the hand. I extended grasp search to sample the surface and find places where the thumb and fingers could press on opposite sides. I used a network based on [PointNet](https://arxiv.org/abs/1612.00593) to give PPO a description of that surface alongside the robot’s joint positions.

On a mixed set of 50 scenes, the baseline now placed **29 objects** and joint-position PPO placed **23**. In 23 of the 27 failures, the hand missed its grip, dropped the object or let it turn between the fingers.

I first changed what joint-position PPO earned credit for. I tried rewarding a steady hold, penalising lost contact and putting more weight on the final placement. On the same 20 scenes, none beat the policy rewarded for following the demonstration. In one replay, the steady-hold policy brought a mug inside and left it upright. It stayed stable for only 0.57 seconds before the deadline.

Watching the fingers close showed me how a grip could go wrong before the lift. The thumb and one finger could pinch the object while the third caught an edge, leaving the object free to pivot. I changed the search to fit the hand opening to the object’s width, then adjust the joints to seat the inner pads. [FRoGGeR](https://pculbertson.github.io/assets/pdf/li2023a.pdf) informed the reach and collision checks. [SpringGrasp](https://roboticsproceedings.org/rss20/p042.html) prompted me to check how contact formed as the fingers closed.

Even a well-placed finger could press too hard. If the motor aimed for 45° and the finger met the mug at 30°, the motor kept pushing to close the gap. PPO could change the pressure only by changing the angle. I gave it direct control over finger effort during the carry. Drawing on [Grasp to Act](https://arxiv.org/abs/2602.20466), I used the load on each pad to reward a secure hold and penalise lost contact.

## Learning where to grip and how hard to squeeze

Fitting a grasp before every pickup took time. Inspired by [UniDexGrasp](https://arxiv.org/abs/2303.00938), I trained a **grasp generator** on 76 verified examples. It predicted a wrist pose and finger positions from the object and scene geometry. On 50 scenes that grasp search had solved, the same controller placed **45/50** with generated grasps. Median preparation time fell from **16.4 to 2.6 seconds**.

I took a similar approach to effort. [Rajeswaran and colleagues](https://www.roboticsproceedings.org/rss14/p49.html) used demonstrations to initialise a dexterous hand policy. My examples came from the baseline. A small **force network** learned to predict the effort at each finger joint from the state of the hand and object.

After training the grip alone, the robot lifted **50/50** objects. Training the arm and grip together reduced that to **44/50**. I kept the newly learned arm movements and restored the grip from the checkpoint that had lifted all 50. This **learned-force controller** recovered every pickup, yet placed only **37/50**.

## Twelve mugs lifted, four placed

Some mugs tipped as the hand opened. I added a **release head** so PPO could adjust the effort used to open the fingers at the scheduled release. The aim was to let go cleanly so the hand could pull away without dragging or tipping the mug. Placements rose from **4/12 to 5/12**.

Other failures began before the fingers opened. In one scene, the closest the arm could get to the planned wrist position was 7.4 cm away. The mug fit inside the container, but the chosen grip made that spot difficult to reach.

I kept the policy and pickup grasps fixed and tried **placement search**. When the demonstrated destination was unusable, the planner looked for another position and angle where the arm could set down the mug and the hand had room to withdraw. It placed **8/12** mugs. That gave me a reason to train the generator to propose a grasp and a reachable release pose together.

## How I reached 92 out of 100

Before changing the generator, I checked how the open hand approached its chosen grasp. It could bump the object before the fingers closed. I made the planner check that path and look for another route to the same grasp if it found an obstruction. At 100k steps, PPO scored **74/100** with the baseline approach and **88/100** with the corrected approach on the same scenes.

I then trained the generator to offer four grasp and release pairs. A neural **ranker** ordered them, and the planner used the first pair it could reach. One PPO policy corrected the arm throughout the motion. Its **acquisition head** adjusted finger positions as the hand closed, the force network controlled the squeeze, and the release head adjusted the opening effort.

The force network began by copying the baseline’s grip commands. After about 12k steps I froze the part that processed the hand and object state. At 50k I retrained the generator with successful PPO attempts alongside the baseline examples. With dimensions varied by **±10%**, the **92/100 controller** placed every carton (18/18), bottle (30/30) and prism (26/26), plus 18/26 mugs at 100k. Four mugs slipped during the carry and four failed at pickup or lift.

A separate run kept the generator fixed and started training the arm earlier. It reached **91/100** at 25k. Refitting the generator once more with the 92/100 policy held fixed also gave **91/100**. I saw little reason to keep retraining the generator.

## Why the hand missed L-block pickups

I replaced cartons and mugs with cups and L-blocks, kept bottles and prisms, and widened the size range to **±20%**. A fresh run with the same architecture and a fixed generator placed **78/100** objects at 100k, including just **14/25 L-blocks**.

Five blocks barely left the table. PPO asked the fingers to close, but the motor controller pulled unloaded fingers back towards their earlier positions. I fixed the opposing commands so the fingers could keep closing until they made contact. The saved policy then placed four of those five blocks, raising the full score to **83/100**. A fresh run reached **88/100 at 100k**, including **22/25 L-blocks**.

The grip could still weaken as the rest of the policy learned. Restoring the baseline-trained force network in an earlier replay had rescued two L-block pickups. I used that result to build a **protected-force controller**. I froze the network as a **grip reference**. It still predicted effort at every step, and PPO learned how much to add or subtract. With those corrections it placed **31/50** objects, compared with **27/50** when I switched them off.

I combined that grip reference and correction with the arm, acquisition and release controls from the 92/100 controller. This gave me the **merged controller**.

## Letting PPO steer the object into the opening

I switched off placement search to see how well the merged controller could use the generator’s release pose. To speed up grasp fitting, I trained the generator on examples from level 1, which allows a quarter of the fitting steps used at level 4 in the earlier runs.

The robot lifted all 25 prisms, but every prism touched a wall before release. Only **5/25** placements succeeded. When I replayed the same pickups and shifted the arm’s target towards the centre of the opening, the robot placed **16/25**, including the original five.

That was the reason for the **placement head**. Its two outputs let PPO shift the carry target left or right and forward or back. PPO could see the gap to each edge, including how far the object overhung it. I rewarded progress towards getting it inside, upright and supported, then letting go and allowing it to settle. I measured progress through changes in the placement score between steps, drawing on [Ng, Harada and Russell’s work on reward shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).

A bonus for first entering the opening reduced the 50k score from **82 to 78**. Requiring rim clearance for descent credit and penalising pressure on the wall reduced the 100k score from **84 to 78**. I kept the simpler reward.

With a generator trained on 128 successful baseline examples and both the generator and grip reference frozen, PPO reached **89/100 at 250k**. The analytical baseline placed **50/100** on the same scenes. Trying other proposals from the generator rescued five of the 11 failures, all L-blocks.

## What changed when I turned the objects

Every object in that test started at 90°, with a 207 × 205 mm opening. Even then, the wrist could reach its target while a prism caught the rim. I changed the inverse kinematics to account for how the object sat in the hand at lift-off. The arm tracked the object’s planned centre and tilt while allowing it to turn about its own axis. A fresh run with this **planned-tilt controller** reached **90/100** at 50k, including **24/25 prisms**.

I then varied the starting angle and the opening dimensions. Turning a bottle barely changes where the fingers land. Turning an L-block can leave a finger closing on empty space. A generator trained on the varied scenes gave **37/100** at 50k. A run with analytical grasp search and learned turning reached **69/100** on the same scenes. Both changes could have helped. I kept analytical search because I could inspect where each finger would land.

Some objects fit through the opening at their pickup angle but would catch the rim at the angle shown in the demonstration. To study placement separately, I kept the random angles and opening sizes but required at least **5 mm per side** when the object was centred at the planned descent angle. The robot still had to line it up.

## What the hand could tell PPO before release

An L-block that shifted in the hand could now hit the rim even if the wrist followed the plan. I gave the grip correction six measurements of how far the object had shifted and turned relative to the hand since lift-off. I also penalised losing the grip or letting the object turn too far during the carry.

From the way the object sat in the hand, I estimated the gaps to all four walls at rim entry and at release. The placement head could use those estimates before the object reached the rim. As it descended, the penalty for overhang increased. This controller placed **79/100 at 100k** and **81/100 at 200k**, including **19/25 L-blocks** at 200k.

I then removed one component at a time. At 100k, removing the clearance estimates reduced the score from 79 to **54**. Removing the placement head gave **44**, and learning effort without the grip reference gave **46**. I kept all three.

Two branches of the policy had been correcting the arm. A **single actor** scored **75/100** at 100k with about a third fewer trainable parameters. I chose it for the next experiments. With a revised grasp search, it scored **63/100** at 50k with the surface point encoder and **70/100** without it. Removing the grip reference’s own point encoder also gave **70/100**. I kept the surface geometry in the planner and used numerical measurements in both networks.

## Where the fingers landed on an L-block

That last run placed just **13/25 L-blocks**. Looking down on a block, I could see the thumb lying flat against one face while an opposing finger barely caught an edge. Even a firm pinch at one end left the other end free to tip.

I changed the search to find opposing surfaces with room for the pads. The **grasp ranker** favours broad pad contact. To compare grips with similar support, it draws a line from the thumb to the opposing fingers as seen from above. A line closer to the object’s centre of mass scores better. The planner checks up to four approaches and takes the first feasible one. It uses the same geometry checks for every shape, without simulating a pickup to score it.

## Training the released model

Moving a finger changes how hard it needs to push. I had been reusing effort records from a fixed opening and starting angle, so I collected new examples with the current grasp search. At first I kept every episode that contained effort samples. That run placed **80/100** objects at 50k, but inspecting the records showed that I was teaching the hand to copy grips that later failed.

I wanted examples of a sustained hold even when the baseline missed the placement. I now require a lift of at least **10 mm** clear of the table. I check hand contact every **50 ms** until release and discard the episode if the hand loses the object. Of the **128 accepted episodes**, I use 24 per shape to train the grip reference and eight per shape to check its predictions. I freeze the network at the epoch with the lowest error on those 32 held-out episodes.

For the released model, I used the [hand calibration script](controller/hand_calibration.py) to set how strongly the finger motors respond to grip and release corrections. I also corrected the critic, the network that estimates future reward. It now uses the same measurements of movement in the hand when PPO collects experience and when it updates the policy.

At **50,176 training steps**, the [released model](runs/production) placed **76 of 100 objects** in [validation](runs/production/evaluations/summary.csv). Two of the 24 failures occurred during planning. L-blocks remained the hardest to place. Since the effort records, calibration and critic all changed between runs, I can’t attribute the difference to any one of them.

| Bottle | Cup | Triangular prism | L-block | Total |
|---:|---:|---:|---:|---:|
| 21/25 | 21/25 | 18/25 | 16/25 | **76/100** |

## How the controller works today

The demonstration supplies the motion. The planner chooses a grasp and finds a path. One PPO actor learns corrections from a shared reward. The same seven finger commands change purpose as the hand closes, holds the object and lets go.

| Component | Type | What it does |
|---|---|---|
| Grasp search and ranker | Geometry algorithms | Find supported grips and try balanced approaches first. |
| Motion planner | Path planning and inverse kinematics | Plans the approach and tracks the object’s position and tilt during the carry. |
| Single actor | Neural network | Processes 205 robot and task measurements for the control heads. |
| Arm corrections | PPO outputs | Adjust seven arm joint targets. |
| Acquisition head | PPO outputs | Adjusts finger positions until the hand takes hold. |
| Grip reference | Frozen neural network | Predicts effort for seven finger joints from 198 measurements. |
| Grip correction | PPO outputs | Adjusts the reference effort as the object shifts in the hand. |
| Placement head | PPO outputs | Shifts the carry target horizontally to clear the rim. |
| Release head | PPO outputs | Adjusts the effort used to open the fingers. |
