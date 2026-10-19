"""Extract numbered native-pixel crops for manual point and event review."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from controller.demonstration.calibration.extract import sha256


def extract(video: Path, output: Path, times: list[float], roi: list[int]):
    if output.exists():
        raise FileExistsError(output)
    if not times or not np.isfinite(times).all() or min(times) < 0:
        raise ValueError("Review times must be finite and nonnegative")
    if len(roi) != 4 or any(type(value) is not int for value in roi):
        raise ValueError("ROI must contain four integer pixel coordinates")
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    x0, y0, x1, y1 = roi
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        capture.release()
        raise ValueError("ROI must be inside the video")
    output.mkdir(parents=True)
    records, thumbnails = [], []
    try:
        # Phone recordings can have variable frame timing. Seeking and then
        # reading CAP_PROP_POS_FRAMES gave incorrect frame IDs on this pilot.
        # Count sequentially instead; source PTS is the authoritative time.
        targets = iter(sorted(set(times)))
        target = next(targets)
        frame_id = -1
        while target is not None:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode requested time {target}s")
            frame_id += 1
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if timestamp < target:
                continue
            crop = frame[y0:y1, x0:x1].copy()
            name = f"frame_{frame_id:04d}.jpg"
            if not cv2.imwrite(str(output / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 97]):
                raise OSError(name)
            records.append({"frame": frame_id, "seconds": timestamp, "image": name, "roi": roi})
            scale = 500 / crop.shape[1]
            small = cv2.resize(crop, None, fx=scale, fy=scale)
            tile = cv2.copyMakeBorder(small, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(tile, f"frame {frame_id} | {timestamp:.3f}s | origin {x0},{y0}",
                        (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
            thumbnails.append(tile)
            while target is not None and target <= timestamp:
                target = next(targets, None)
    finally:
        capture.release()
    for start in range(0, len(thumbnails), 6):
        batch = thumbnails[start:start+6]
        while len(batch) % 3:
            batch.append(np.zeros_like(batch[0]))
        sheet = np.vstack([np.hstack(batch[i:i+3]) for i in range(0, len(batch), 3)])
        if not cv2.imwrite(str(output / f"sheet_{start//6:02d}.jpg"), sheet):
            raise OSError("Cannot write review sheet")
    (output / "manifest.json").write_text(json.dumps({"video_sha256": sha256(video), "frames": records}, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=Path("Humaniod project/pilot.mp4"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--times", type=float, nargs="+", required=True)
    parser.add_argument("--roi", type=int, nargs=4, default=[1800, 850, 3350, 2160])
    args = parser.parse_args()
    extract(args.video, args.output, args.times, args.roi)


if __name__ == "__main__":
    main()
