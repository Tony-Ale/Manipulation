"""Lucas-Kanade baseline with forward/backward checks and explicit reseeding.

Lost tracks stay lost until a reviewed manual correction is supplied. We never
silently interpolate through a hand or the container rim.
"""

import argparse
import time
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from controller.demonstration.calibration.extract import sha256
from .data import frames, load_annotations, save_json, to_local, to_original


def flow_step(previous: np.ndarray, current: np.ndarray, points: np.ndarray):
    """Return candidate coordinates and quality metrics in working-image pixels."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    options = dict(winSize=(25, 25), maxLevel=4,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .01),
                   minEigThreshold=1e-4)
    forward, forward_ok, error = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if forward is None:
        count = len(points)
        return points[:, 0].copy(), np.zeros(count, bool), np.full(count, np.inf), np.full(count, np.inf)
    backward, backward_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **options)
    if backward is None:
        count = len(points)
        return forward[:, 0], np.zeros(count, bool), np.full(count, np.inf), np.full(count, np.inf)
    fb = np.linalg.norm(backward[:, 0] - points[:, 0], axis=1)
    xy = forward[:, 0]
    error = error.ravel()
    height, width = current.shape
    valid = (forward_ok.ravel().astype(bool) & backward_ok.ravel().astype(bool)
             & np.isfinite(xy).all(axis=1) & np.isfinite(fb) & (fb <= 1.0) & (error <= 25)
             & (xy[:, 0] >= 12) & (xy[:, 0] < width-12)
             & (xy[:, 1] >= 12) & (xy[:, 1] < height-12))
    return xy, valid, fb, error


def track(annotations: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    document, video = load_annotations(annotations)
    cv2.setNumThreads(1)
    output.mkdir(parents=True)
    copyfile(annotations, output / "input_annotations.json")
    roi = document["roi_xyxy"]
    size = (960, round((roi[3]-roi[1]) * 960 / (roi[2]-roi[0])))
    points = to_local(np.array([p["seed_uv_px"] for p in document["points"]]), roi, size).astype(np.float32)
    ids = [p["id"] for p in document["points"]]
    by_frame = {}
    for correction in document["corrections"]:
        by_frame.setdefault(correction["frame"], []).append(correction)
    tracks, valid_rows, timestamps, fb_rows, error_rows = [], [], [], [], []
    active = np.ones(len(points), bool)
    started = time.perf_counter()
    previous = None
    for index, seconds, bgr in frames(video, roi, size[0]):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fb, errors = np.zeros(len(points)), np.zeros(len(points))
        if previous is not None:
            indices = np.flatnonzero(active)
            if len(indices):
                candidates, good, roundtrip, residual = flow_step(previous, gray, points[indices])
                points[indices] = candidates
                active[indices] &= good
                fb[indices], errors[indices] = roundtrip, residual
        for interval in document["invalid_intervals"]:
            if interval["start_frame"] <= index <= interval["end_frame"]:
                active[ids.index(interval["point"])] = False
        for correction in by_frame.get(index, []):
            point = ids.index(correction["point"])
            points[point] = to_local(np.array(correction["uv_px"]), roi, size)
            active[point] = True
            fb[point], errors[point] = 0., 0.
        tracks.append(to_original(points.copy(), roi, size))
        valid_rows.append(active.copy())
        timestamps.append(seconds)
        fb_rows.append(fb)
        error_rows.append(errors)
        previous = gray
        if (index + 1) % 100 == 0:
            print(f"Tracked {index + 1} frames", flush=True)
    np.savez_compressed(output / "raw_tracks.npz", uv_px=np.asarray(tracks), visible=np.asarray(valid_rows),
                        timestamp_seconds=np.asarray(timestamps), fb_error_work_px=np.asarray(fb_rows),
                        photometric_error=np.asarray(error_rows))
    save_json(output / "run.json", {"backend": "lucas_kanade", "annotation_sha256": sha256(annotations),
              "video_sha256": document["video_sha256"], "point_ids": ids, "frame_count": len(tracks),
              "working_size": size, "roi_xyxy": roi, "tracking_seconds": time.perf_counter()-started,
              "opencv_version": cv2.__version__, "complete_video": True,
              "quality": "25x25 window, 4 pyramid levels; FB<=1 work pixel; photometric error<=25. No automatic reacquisition after loss."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations/tracking.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    track(args.annotations, args.output)


if __name__ == "__main__":
    main()
