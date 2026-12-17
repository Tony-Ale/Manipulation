"""Input validation and explicit image-coordinate transforms."""

import json
from pathlib import Path

import cv2
import numpy as np

from controller.demonstration.calibration.extract import sha256


def save_json(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _expand_labels(document: dict) -> None:
    """Expand shared annotations into the point order used by the tracker."""
    seed = document.pop("seed_frame")
    if seed != 0:
        raise ValueError("Initial seeds must be at frame zero; use corrections for later anchors")
    document["points"] = [
        {"id": p["id"], "object": name, "xyz_m": p.get("xyz_m"),
         "seed_frame": seed, "seed_uv_px": p["seed_uv_px"]}
        for name, points in document["points"].items() for p in points
    ]
    for field in ("corrections", "checks"):
        document[field] = [
            {"frame": group["frame"], "point": label["point"], "uv_px": label["uv_px"],
             "source_seconds": group["source_seconds"]}
            for group in document[field] for label in group["labels"]
        ]
    document["invalid_intervals"] = [
        {"point": point, "start_frame": interval["start_frame"],
         "end_frame": interval["end_frame"], "reason": interval["reason"]}
        for interval in document["invalid_intervals"] for point in interval["points"]
    ]


def load_annotations(path: Path, *, verify_video: bool = True) -> tuple[dict, Path]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 2:
        raise ValueError("Unsupported annotation schema")
    _expand_labels(document)
    size = np.asarray(document["image_size"])
    roi = np.asarray(document["roi_xyxy"])
    if (size.shape != (2,) or np.any(size <= 0) or roi.shape != (4,)
            or size.dtype.kind not in "iu" or roi.dtype.kind not in "iu"):
        raise ValueError("Invalid image size or ROI")
    if np.any(roi[:2] < 0) or np.any(roi[2:] > size) or np.any(roi[2:] <= roi[:2]):
        raise ValueError("ROI must be inside the image")
    ids = [p["id"] for p in document["points"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Point IDs must be unique and nonempty")
    extent = np.asarray(document["carton_dimensions_m"], dtype=float)
    if extent.shape != (3,) or not np.isfinite(extent).all() or np.any(extent <= 0):
        raise ValueError("Carton dimensions must be three positive finite lengths in metres")
    for point in document["points"]:
        xy = np.asarray(point["seed_uv_px"], dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy < roi[:2]) or np.any(xy >= roi[2:]):
            raise ValueError("Seed outside tracking ROI")
        if point["object"] not in {"carton", "container"}:
            raise ValueError("Unknown object")
        if point["object"] == "carton":
            xyz = np.asarray(point["xyz_m"], dtype=float)
            if xyz.shape != (3,) or not np.all(np.isclose(xyz, 0) | np.isclose(xyz, extent)):
                raise ValueError("Carton points must be measured cuboid corners")
    seen = set()
    for field in ("corrections", "checks"):
        for item in document[field]:
            key = (item["frame"], item["point"])
            if item["point"] not in ids or type(item["frame"]) is not int or item["frame"] < 1 or key in seen:
                raise ValueError("Invalid/duplicate observation or check/correction leakage")
            seen.add(key)
            xy = np.asarray(item["uv_px"], dtype=float)
            if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy >= size):
                raise ValueError("Invalid manual coordinates")
            if field == "corrections" and (np.any(xy < roi[:2]) or np.any(xy >= roi[2:])):
                raise ValueError("Correction outside tracking ROI")
    for item in document["invalid_intervals"]:
        if (item["point"] not in ids or type(item["start_frame"]) is not int
                or type(item["end_frame"]) is not int
                or not 0 <= item["start_frame"] <= item["end_frame"] or not item["reason"]):
            raise ValueError("Invalid visibility interval")
        for correction in document["corrections"]:
            if (correction["point"] == item["point"]
                    and item["start_frame"] <= correction["frame"] <= item["end_frame"]):
                raise ValueError("Correction conflicts with an invalid interval")
    last_start = -1
    for event in document["events"]:
        start, end = event["start_frame"], event["end_frame"]
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end
                or start < last_start or not event["name"] or not event["evidence"]):
            raise ValueError("Invalid or unordered event interval")
        last_start = start
    video = (path.parent / document["video"]).resolve()
    if verify_video and sha256(video) != document["video_sha256"]:
        raise ValueError("Video changed since annotation")
    return document, video


def timed_events(document, times):
    """Use the recording's timestamps for each annotated event interval."""
    events = []
    for event in document["events"]:
        start, end = event["start_frame"], event["end_frame"]
        if not 0 <= start <= end < len(times):
            raise ValueError("Event references a missing frame")
        events.append({**event, "start_seconds": float(times[start]), "end_seconds": float(times[end])})
    return events


def to_local(points: np.ndarray, roi: list[int], size: tuple[int, int]) -> np.ndarray:
    """Map native pixel centres through an OpenCV resize (half-pixel convention)."""
    offset = np.asarray(roi[:2])
    scale = np.asarray(size) / (np.asarray(roi[2:]) - offset)
    return (np.asarray(points) - offset + .5) * scale - .5


def to_original(points: np.ndarray, roi: list[int], size: tuple[int, int]) -> np.ndarray:
    offset = np.asarray(roi[:2])
    scale = np.asarray(size) / (np.asarray(roi[2:]) - offset)
    return (np.asarray(points) + .5) / scale - .5 + offset


def frames(video: Path, roi: list[int], width: int):
    """Stream decoded frames with actual timestamps; never load a 4K clip at once."""
    if width < 1:
        raise ValueError("Working width must be positive")
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    x0, y0, x1, y1 = roi
    native_width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    native_height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not 0 <= x0 < x1 <= native_width or not 0 <= y0 < y1 <= native_height:
        capture.release()
        raise ValueError("Tracking ROI is outside the decoded video")
    height = round((y1-y0) * width / (x1-x0))
    expected_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        index = 0
        previous_time = -1.
        while True:
            ok, image = capture.read()
            if not ok:
                if index < expected_count:
                    raise ValueError(f"Video decoding stopped early at frame {index}/{expected_count}")
                break
            seconds = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if seconds <= previous_time:
                raise ValueError("Decoded timestamps must increase strictly")
            previous_time = seconds
            yield index, seconds, cv2.resize(image[y0:y1, x0:x1], (width, height), interpolation=cv2.INTER_AREA)
            index += 1
        if index == 0:
            raise ValueError("Video contains no decodable frames")
    finally:
        capture.release()
