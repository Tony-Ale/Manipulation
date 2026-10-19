"""Stream reprojection review and an equal-scale camera-frame 3D overview."""

import cv2
import numpy as np

from controller.demonstration.tracking.data import frames, to_local
from .pose import EDGES, apply, cuboid, project


def text(image, value, y, colour=(235,235,235), scale=.5, x=12):
    cv2.putText(image, value, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


class TrajectoryView:
    """A fixed isometric view, preserving equal metric scale on all three axes."""

    def __init__(self, rows, dimensions, size=(500,812)):
        self.rows, self.box, self.size = rows, cuboid(dimensions), size
        self.basis = np.array([[1,0,-1], [1,-2,1]], dtype=float)
        self.basis /= np.linalg.norm(self.basis, axis=1)[:,None]
        coordinates = [apply(np.array(row["T_camera_carton"]["matrix"]), self.box)
                       for row in rows if row["pose_valid_for_diagnostics"]]
        if coordinates:
            projected = np.concatenate(coordinates) @ self.basis.T
            low, high = projected.min(axis=0), projected.max(axis=0)
        else:
            low, high = np.array([0.,0.]), np.array([1.,1.])
        self.midpoint = (low+high)/2
        self.scale = min((size[0]-80)/max(high[0]-low[0], .05),
                         (size[1]-280)/max(high[1]-low[1], .05))
        self.background = self.draw_background()

    def pixels(self, xyz):
        uv = (np.asarray(xyz) @ self.basis.T-self.midpoint)*self.scale
        return np.rint(uv*np.array([1,-1])+[self.size[0]/2,self.size[1]/2]).astype(int)

    def draw_background(self):
        width, height = self.size
        image = np.full((height,width,3), 24, np.uint8)
        text(image, "PROVISIONAL 3D | CAMERA FRAME", 28, (60,210,255), .55)
        text(image, "Equal scale; positions in metres", 54)
        text(image, "Separate segments are NOT joined", 78)
        previous = None
        segments = {}
        palette = [(80,190,245),(255,180,80),(110,230,110),(210,140,255)]
        for row in self.rows:
            if not row["pose_valid_for_diagnostics"]:
                previous = None
                continue
            point = tuple(self.pixels(row["centre_camera_m"]))
            colour = palette[row["segment"] % len(palette)]
            segments.setdefault(row["segment"], []).append(row)
            if previous is not None:
                cv2.line(image, previous, point, colour, 2, cv2.LINE_AA)
            cv2.circle(image, point, 2, colour, -1)
            previous = point
        for segment, entries in segments.items():
            first, last = entries[0], entries[-1]
            label = f"S{segment+1}: {first['timestamp_seconds']:.2f}-{last['timestamp_seconds']:.2f}s"
            point = self.pixels(first["centre_camera_m"])
            label_width = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.42,1)[0][0]
            x = int(np.clip(point[0]+8,12,width-label_width-12))
            y = int(np.clip(point[1]-14,175,height-155))
            text(image,label,y,palette[segment % len(palette)],.42,x)
        if not any(row["pose_valid_for_diagnostics"] for row in self.rows):
            text(image, "No poses passed the diagnostic gates", height//2)
        # Direction key is separate from the scene: it is not the camera origin.
        origin = np.array([85,height-90])
        for axis, colour, name in zip(np.eye(3), [(80,80,255),(80,230,80),(255,160,80)], ["X","Y","Z"]):
            delta = (axis @ self.basis.T)*50*np.array([1,-1])
            endpoint = tuple(np.rint(origin+delta).astype(int))
            cv2.arrowedLine(image, tuple(origin), endpoint, colour, 2, tipLength=.15)
            cv2.putText(image, name, endpoint, cv2.FONT_HERSHEY_SIMPLEX,.5,colour,1,cv2.LINE_AA)
        text(image, "Axis directions", height-22, scale=.45)
        length_px = max(1,round(.05*self.scale))
        cv2.line(image,(width-30-length_px,height-70),(width-30,height-70),(220,220,220),2)
        text(image, "50 mm (model scale)",height-45,scale=.42,x=max(150,width-200))
        return image

    def draw(self, row=None):
        image = self.background.copy()
        if row is None:
            return image
        text(image, f"Frame {row['frame']} | {row['timestamp_seconds']:.3f}s",110)
        if not row["pose_valid_for_diagnostics"]:
            text(image, "POSE MISSING / REJECTED",140,(90,90,255))
            return image
        matrix = np.array(row["T_camera_carton"]["matrix"])
        points = self.pixels(apply(matrix,self.box))
        for first, second in EDGES:
            cv2.line(image,tuple(points[first]),tuple(points[second]),(90,255,140),2,cv2.LINE_AA)
        centre = row["centre_camera_m"]
        text(image, "Centre: " + ", ".join(f"{value:.3f}" for value in centre) + " m",140,scale=.45)
        sensitivity = row.get("camera_sensitivity")
        if sensitivity and sensitivity["maximum_pairwise_centre_separation_m"] is not None:
            spread = 1000*sensitivity["maximum_pairwise_centre_separation_m"]
            text(image,f"Camera-model spread: {spread:.1f} mm",163,(60,210,255),.45)
        return image


def draw_box(image, uv, colour):
    if not np.isfinite(uv).all() or np.abs(uv).max() > 1e6:
        return
    pixels = np.rint(uv).astype(int)
    for first, second in EDGES:
        cv2.line(image,tuple(pixels[first]),tuple(pixels[second]),colour,1,cv2.LINE_AA)


def render_outputs(video, output, annotation, camera, rows, reference_pose, reference):
    cv2.setNumThreads(1)
    roi = annotation["roi_xyxy"]
    size = (960, round((roi[3]-roi[1])*960/(roi[2]-roi[0])))
    even_height = size[1]+size[1]%2
    plot = TrajectoryView(rows,annotation["carton_dimensions_m"],(500,even_height))
    if not cv2.imwrite(str(output / "trajectory_3d.png"),plot.draw()):
        raise OSError("Cannot save trajectory image")
    box = cuboid(annotation["carton_dimensions_m"])
    reference_box = cuboid(reference["inside_dimensions_m"])
    fps = (len(rows)-1)/(rows[-1]["timestamp_seconds"]-rows[0]["timestamp_seconds"])
    encoded_size = (1460,even_height)
    writer = cv2.VideoWriter(str(output / "reprojection.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,encoded_size)
    if not writer.isOpened():
        raise RuntimeError("Cannot open video encoder")
    labels = {point["id"]:point for point in annotation["points"]}
    samples = set(np.linspace(0,len(rows)-1,12,dtype=int))
    tiles, count = [], 0
    try:
        for index, seconds, image in frames(video,roi,size[0]):
            if index >= len(rows) or abs(seconds-rows[index]["timestamp_seconds"]) > .001:
                raise ValueError("Source video and pose timestamps disagree")
            row = rows[index]
            if reference_pose["valid"]:
                uv = project(reference_pose["matrix"],reference_box,camera)
                draw_box(image,to_local(uv,roi,size),(190,130,70))
            if row["pose_valid_for_diagnostics"]:
                matrix = np.array(row["T_camera_carton"]["matrix"])
                draw_box(image,to_local(project(matrix,box,camera),roi,size),(40,220,255))
                for point_id in row["inlier_point_ids"]:
                    uv = project(matrix,[labels[point_id]["xyz_m"]],camera)[0]
                    position = tuple(np.rint(to_local(uv,roi,size)).astype(int))
                    cv2.circle(image,position,4,(70,255,100),1,cv2.LINE_AA)
            cv2.rectangle(image,(0,0),(size[0],112),(24,24,24),-1)
            text(image,f"Frame {index} | source {seconds:.3f}s | {row['diagnostics']['reason']}",25)
            text(image,"Yellow: predicted carton | Blue: approximate container hypothesis",51)
            text(image,"Hidden edges are predictions, NOT observed measurements",77)
            text(image,"CALIBRATION PROVISIONAL | NOT FOR ROBOT EXECUTION",102,(60,210,255))
            if even_height > size[1]:
                image = cv2.copyMakeBorder(image,0,1,0,0,cv2.BORDER_CONSTANT)
            combined = np.hstack([image,plot.draw(row)])
            writer.write(combined)
            if index in samples:
                tiles.append(cv2.resize(combined,(730,even_height//2)))
            count += 1
    finally:
        writer.release()
    if count != len(rows):
        raise ValueError("Incomplete source video rendering")
    while len(tiles) < 12:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,12,2)])
    if not cv2.imwrite(str(output / "contact_sheet.jpg"),sheet):
        raise OSError("Cannot write contact sheet")
    capture = cv2.VideoCapture(str(output / "reprojection.mp4"),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    decoded = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image.shape[1::-1] != encoded_size:
                raise ValueError("Encoded movie dimensions changed")
            decoded += 1
    finally:
        capture.release()
    if decoded != count:
        raise ValueError("Encoded movie frame count differs from source")
    return {"decoded_frames":decoded,"size":list(encoded_size),"fps":fps,
            "timing":"CFR review movie; JSON source timestamps remain authoritative."}
