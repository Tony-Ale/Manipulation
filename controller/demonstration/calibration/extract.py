"""Extract timestamped calibration candidates without modifying the source video.

Example: python -m controller.demonstration.calibration.extract --video "Humaniod project/calibration.mp4"
         --output outputs/calibration_frames --start 7 --stop 82 --interval 2
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    """Hash in chunks so a 500 MB phone video is not loaded into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(video: Path, output: Path, times: list[float]) -> dict:
    """Save full-resolution PNGs, a manifest, and numbered contact sheets.

    OpenCV seeks using timestamps. Record the actual decoded timestamp and frame
    index as well: phone recordings need not have exactly constant frame spacing.
    Contact sheets are previews only; annotations use original pixel coordinates.
    """
    if not times or not np.all(np.isfinite(times)) or min(times) < 0:
        raise ValueError("Provide nonnegative, finite sample times.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {output}")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    output.mkdir(parents=True, exist_ok=True)
    frames, thumbnails = [], []
    try:
        size = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        for number, requested in enumerate(times):
            capture.set(cv2.CAP_PROP_POS_MSEC, requested * 1000)
            success, frame = capture.read()
            if not success:
                raise ValueError(f"Could not decode frame near {requested}s.")
            name = f"view_{number:02d}.png"
            if not cv2.imwrite(str(output / name), frame):
                raise OSError(f"Could not save {name}")
            frames.append({"id": f"view_{number:02d}", "image": name,
                           "requested_seconds": requested,
                           "timestamp_seconds": capture.get(cv2.CAP_PROP_POS_MSEC) / 1000,
                           "frame_index": int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1})
            thumbnail = np.zeros((295, 480, 3), dtype=np.uint8)
            thumbnail[25:] = cv2.resize(frame, (480, 270))
            cv2.putText(thumbnail, f"{number:02d} | {requested:.1f}s", (10, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            thumbnails.append(thumbnail)
            print(f"Extracted {name} at {frames[-1]['timestamp_seconds']:.3f}s", flush=True)
    finally:
        capture.release()
    manifest = {"video": str(video.resolve()), "sha256": sha256(video),
                "image_size": size, "frames": frames}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Twelve images per sheet keep individual views readable during inspection.
    for start in range(0, len(thumbnails), 12):
        batch = thumbnails[start:start + 12]
        while len(batch) % 3:
            batch.append(np.zeros_like(thumbnails[0]))
        sheet = np.vstack([np.hstack(batch[i:i+3]) for i in range(0, len(batch), 3)])
        cv2.imwrite(str(output / f"sheet_{start // 12:02d}.jpg"), sheet)
    return manifest


