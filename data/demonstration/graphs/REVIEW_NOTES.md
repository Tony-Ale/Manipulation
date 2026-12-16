# Contact and grasp review

## How the hand held the carton

At frame 177, the visible thumb marks one side of the human grasp. Projecting the [labelled pixel](../../annotations/keyframes.json) onto the assumed front face places it at approximately **(93.43, 89.00, 16.66) mm** in carton coordinates.

Moving the label by 15 pixels in eight directions kept every projection on that face. The largest shift was 5.58 mm. This check measures how sensitive the estimate is to the chosen pixel. The robot’s [grasp search](../../../controller/grasp_search.py) chooses its own finger contacts and wrist angle.

## How placement was recorded

At frame 357, the rim hides the bottom of the carton. The graph records support inside the container as an inference from the visible placement. Contacts between the hand and the floor or container remain unknown.

The [reconstruction](../reconstruction/REPORT.md) has a gap from frame 305 to 386. The graph leaves the carton pose empty at frame 357. The [exported reference](../reference.json) fills that frame by interpolating between frames 304 and 387 and marks its origin as `pchip_slerp_inference`.

[Task plan](REPORT.md) · [Graph and export guide](../../../controller/demonstration/graphs/README.md)
