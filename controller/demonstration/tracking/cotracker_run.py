"""Bounded-window CoTracker3 CPU inference, using the official online predictor.

Raw visibility is a model decision, NOT proof of a reliable geometric observation.
The review/export stage applies independent visibility annotations and checks.
"""

import argparse
import importlib.metadata
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from controller.demonstration.calibration.extract import sha256
from .data import frames, load_annotations, save_json, to_local, to_original

CHECKPOINT_SHA256 = "205d34789f19699d64b22cf93f9b697f15f28d4025240e31532e504109837218"


def run(annotations: Path, output: Path, checkpoint: Path, limit: int | None = None):
    if output.exists():
        raise FileExistsError(output)
    if limit is not None and limit < 1:
        raise ValueError("Frame limit must be positive")
    document, video = load_annotations(annotations)
    import psutil
    import torch
    from cotracker.predictor import CoTrackerOnlinePredictor

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading official CoTracker3 online weights", flush=True)
        torch.hub.download_url_to_file(
            "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth",
            str(checkpoint), progress=False)
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError("CoTracker checkpoint does not match the verified official weights")
    output.mkdir(parents=True)
    save_json(output / "input_annotations.json", document)
    started = time.perf_counter()
    model = CoTrackerOnlinePredictor(checkpoint=None).eval()
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model.model.load_state_dict(state.get("model", state), strict=True, assign=True)
    del state
    load_seconds = time.perf_counter() - started
    roi = document["roi_xyxy"]
    work_size = (640, round((roi[3]-roi[1]) * 640 / (roi[2]-roi[0])))
    seeds = to_local(np.array([p["seed_uv_px"] for p in document["points"]]), roi, work_size)
    queries = torch.tensor(np.column_stack([np.zeros(len(seeds)), seeds]), dtype=torch.float32)[None]
    buffer, times = [], []
    result_tracks = result_visible = None
    started = time.perf_counter()
    # The first call initializes queries; the first real call processes frames
    # 0..15. Subsequent calls advance eight frames with an eight-frame overlap.
    initialized = False
    processed = 0
    windows = []
    for index, seconds, bgr in frames(video, roi, work_size[0], limit):
        buffer.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        times.append(seconds)
        if len(buffer) == model.step * 2:
            chunk = torch.from_numpy(np.stack(buffer)).permute(0, 3, 1, 2)[None].float()
            if not initialized:
                model(chunk, is_first_step=True, queries=queries, add_support_grid=True)
                initialized = True
            before = time.perf_counter()
            tracks, visible = model(chunk, add_support_grid=True)
            windows.append(time.perf_counter() - before)
            result_tracks = tracks[0].cpu().numpy()
            result_visible = visible[0].cpu().numpy()
            processed = len(times)
            buffer = buffer[model.step:]
            del chunk, tracks, visible
            print(f"Tracked through frame {index}: window {windows[-1]:.2f}s", flush=True)
            save_json(output / "progress.json", {"processed_frames": processed,
                      "tracking_seconds": time.perf_counter()-started, "complete": False})
    if not times:
        raise ValueError("Empty video")
    # Flush only unprocessed frames, retaining the required overlap. The model
    # pads a short terminal window internally; trim results to decoded length.
    if len(times) > processed:
        chunk = torch.from_numpy(np.stack(buffer)).permute(0, 3, 1, 2)[None].float()
        if not initialized:
            model(chunk, is_first_step=True, queries=queries, add_support_grid=True)
        tracks, visible = model(chunk, add_support_grid=True)
        result_tracks, result_visible = tracks[0].cpu().numpy(), visible[0].cpu().numpy()
    tracks = to_original(result_tracks[:len(times)], roi, work_size)
    visible = result_visible[:len(times)]
    if tracks.shape != (len(times), len(seeds), 2) or not np.isfinite(tracks).all():
        raise ValueError("Incomplete or invalid model output")
    np.savez_compressed(output / "raw_tracks.npz", uv_px=tracks, visible=visible,
                        timestamp_seconds=np.array(times))
    repository = Path(".codex-temp/co-tracker").resolve()
    revision = subprocess.check_output(["git", "-c", f"safe.directory={repository.as_posix()}",
                                        "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    memory = psutil.Process().memory_info()
    save_json(output / "run.json", {"backend": "cotracker3_online", "device": "cpu", "threads": 4,
              "annotation_sha256": sha256(annotations), "video_sha256": document["video_sha256"],
              "point_ids": [p["id"] for p in document["points"]], "frame_count": len(times),
              "roi_xyxy": roi, "working_size": work_size, "source_revision": revision,
              "checkpoint_sha256": checkpoint_hash, "torch_version": importlib.metadata.version("torch"),
              "load_seconds": load_seconds, "tracking_seconds": time.perf_counter()-started,
              "window_seconds": windows, "peak_working_set_gib": getattr(memory, "peak_wset", memory.rss)/2**30,
              "raw_visibility_policy": "Official predictor visibility*confidence > 0.6; review still required.",
              "complete_video": limit is None})
    save_json(output / "progress.json", {"processed_frames": len(times), "complete": limit is None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/stage3/annotations.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(".codex-temp/cotracker-checkpoints/scaled_online.pth"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.annotations, args.output, args.checkpoint, args.limit)


if __name__ == "__main__":
    main()
