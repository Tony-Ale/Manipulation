"""Readable graph cards and a streaming source-video review, with no GUI required."""

import cv2
import numpy as np

from controller.demonstration.tracking.data import frames, to_local


COLOURS = {True: (110, 215, 110), False: (115, 115, 115), None: (70, 190, 250)}


def text(image, value, x, y, scale=.48, colour=(230, 230, 230)):
    cv2.putText(image, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def panel(phase, frame, timestamp, pose_available, size=(540, 812)):
    """A complete contact graph plus a table to disambiguate crossing edges."""
    width, height = size
    canvas = np.full((height, width, 3), 25, np.uint8)
    text(canvas, "OOG | " + phase["state"].replace("_", " ").upper(), 18, 32, .58)
    text(canvas, f"Source frame {frame} | {timestamp:.3f} s", 18, 60)
    text(canvas, "UNCERTAIN TRANSITION" if phase["transition"] else "Stable semantic state", 18, 86,
         colour=(70, 190, 250) if phase["transition"] else (110, 215, 110))
    positions = {"carton": (125, 175), "grasp": (410, 175),
                 "floor": (125, 335), "container": (410, 335)}
    for edge in phase["contacts"]:
        first, second = np.array(positions[edge["source"]]), np.array(positions[edge["target"]])
        value = edge["contact"]
        if value is None:
            for fraction in np.arange(0, 1, .1):
                cv2.line(canvas, tuple(np.rint(first+(second-first)*fraction).astype(int)),
                         tuple(np.rint(first+(second-first)*min(1, fraction+.05)).astype(int)), COLOURS[value], 2)
        else:
            cv2.line(canvas, tuple(first), tuple(second), COLOURS[value], 3 if value else 1, cv2.LINE_AA)
    for name, (x, y) in positions.items():
        cv2.rectangle(canvas, (x-58, y-20), (x+58, y+20), (55, 55, 55), -1)
        text(canvas, name, x-43, y+6, .51)
    cv2.line(canvas, (125, 195), (125, 253), (215, 140, 210), 2)
    cv2.rectangle(canvas, (63, 242), (186, 277), (55, 35, 60), -1)
    text(canvas, "6DoF motion", 72, 264, .43)
    text(canvas, "belongs to carton", 18, 303, .36, (215, 140, 210))
    text(canvas, "RELATIONSHIP                 CONTACT", 18, 395, .45)
    for index, edge in enumerate(phase["contacts"]):
        status = {True: "yes (inferred)", False: "no (inferred)", None: "unknown"}[edge["contact"]]
        y = 428+index*31
        text(canvas, f"{edge['source']} - {edge['target']}", 18, y)
        text(canvas, status, 285, y, colour=COLOURS[edge["contact"]])
    text(canvas, "Carton pose: " + ("provisional" if pose_available else "MISSING - not interpolated"),
         18, 655, .48, (70, 190, 250))
    text(canvas, "Solid green: inferred contact", 18, 690, .43)
    text(canvas, "Grey: inferred absent | dashed: unknown", 18, 715, .43)
    text(canvas, "NOT ROBOT-READY | geometry unvalidated", 18, 767, .49, (70, 190, 250))
    return canvas


def render_plan(plan, video, roi, output):
    """Stream once, verifying original timestamps; JSON remains the timing authority."""
    rows, phases = plan["trajectory"], plan["timeline"]
    cards = []
    for graph in plan["graphs"]:
        phase = next(p for p in phases if p["start_frame"] <= graph["frame"] <= p["end_frame"])
        cards.append(panel(phase, graph["frame"], graph["timestamp_seconds"],
                           rows[graph["frame"]]["T_camera_carton"] is not None))
    write_image(output / "graph_sequence.png", np.concatenate(cards, axis=1))
    width = 960
    crop_height = round((roi[3]-roi[1])*width/(roi[2]-roi[0]))
    height = max(812, crop_height + crop_height % 2)
    fps = (len(rows)-1)/(rows[-1]["timestamp_seconds"]-rows[0]["timestamp_seconds"])
    writer = cv2.VideoWriter(str(output / "oog_review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1500, height))
    if not writer.isOpened():
        raise OSError("Could not open graph review video writer")
    keys = {graph["frame"]: graph for graph in plan["graphs"]}
    cue = plan["grasp_cues"]["carton_surface_cue"]["annotation"]
    key_images, count, phase_index = [], 0, 0
    try:
        for index, seconds, crop in frames(video, roi, width):
            if index >= len(rows) or abs(seconds-rows[index]["timestamp_seconds"]) > .001:
                raise ValueError("Decoded video does not match plan timestamps")
            while index > phases[phase_index]["end_frame"]:
                phase_index += 1
            if index == cue["frame"]:
                marked = crop.copy()
                pixel = tuple(np.rint(to_local(np.array(cue["uv_px"]), roi, (width, crop_height))).astype(int))
                cv2.circle(marked, pixel, 10, (30, 210, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(marked, pixel, (30, 210, 255), cv2.MARKER_CROSS, 24, 2)
                cv2.rectangle(marked, (0, 0), (width, 91), (25, 25, 25), -1)
                text(marked, f"Grasp surface cue | source frame {index}, {seconds:.3f} s", 15, 28, .65)
                text(marked, "Visible thumb area; hidden contact assumed on carton Y=89 mm face.", 15, 55, .55)
                text(marked, "Not a measured contact or robot gripper pose.", 15, 80, .55, (70, 190, 250))
                write_image(output / "grasp_annotation.png", marked)
            canvas = np.full((height, 1500, 3), 25, np.uint8)
            canvas[:crop_height, :width] = crop
            canvas[:, width:] = panel(phases[phase_index], index, seconds,
                                       rows[index]["T_camera_carton"] is not None, (540, height))
            writer.write(canvas)
            if index in keys:
                write_image(output / f"keyframe_{index:04d}.jpg", canvas)
                key_images.append(cv2.resize(canvas, (900, round(height*.6))))
            count += 1
    finally:
        writer.release()
    if count != len(rows) or len(key_images) != len(keys):
        raise ValueError("Rendered video or keyframes are incomplete")
    write_image(output / "keyframe_review.jpg", np.concatenate(key_images, axis=0))
    # Read the encoded file back, not just the number submitted to the writer.
    capture = cv2.VideoCapture(str(output / "oog_review.mp4"))
    decoded = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image.shape[:2] != (height, 1500):
                raise ValueError("Unexpected encoded review dimensions")
            decoded += 1
    finally:
        capture.release()
    if decoded != count:
        raise ValueError("Encoded review could not be decoded in full")
    return {"decoded_frames": decoded, "size": [1500, height], "fps": fps,
            "timing": "CFR review only. Original VFR source timestamps in plan.json are authoritative."}
