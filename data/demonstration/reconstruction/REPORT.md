# Recovering the carton’s path

The solver estimated the carton’s position and orientation in **324 of 451 frames**. The other 127 frames had fewer than four usable carton corners. The [trajectory](trajectory.json) keeps those gaps open so each estimate can be checked against the video.

| Frames with a pose | Count | Gap that follows |
|---|---:|---|
| 0–196 | 197 | 197–221 |
| 222–231 | 10 | 232–251 |
| 252–304 | 53 | 305–386 |
| 387–450 | 64 | End of recording |

## How closely the poses match the images

The solver projects each estimated 3D pose back onto the image and compares the predicted corners with the tracked points. The median root mean square error was **3.62 pixels**. The separate fit of the container rim had an error of **5.48 pixels**.

The [reconstruction inputs](inputs.json) record the camera fit, container dimensions and thresholds. The trajectory includes raw poses and a smoothed path for each continuous segment. The [reference exporter](../../../controller/demonstration/export_reference.py) uses the raw poses and interpolates across gaps to create one continuous path for simulation.

[Reconstruction guide](../../../controller/demonstration/reconstruction/README.md) · [Accuracy checks](REVIEW_NOTES.md) · [Task graphs](../graphs/REPORT.md)
