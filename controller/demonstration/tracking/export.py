"""Export reviewed 2D observations, event intervals and an auditable overlay.

An invalid observation has no accepted coordinates. Raw predictions remain in
the backend's NPZ file; hiding a point is never treated as measuring it.
"""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from controller.demonstration.calibration.extract import sha256
from .data import frames, load_annotations, save_json, to_local


def reviewed_tracks(document, raw, snapshot):
    """Apply review labels without altering or interpolating raw model tracks."""
    for key in ("video_sha256", "image_size", "roi_xyxy", "points"):
        if document[key] != snapshot[key]:
            raise ValueError(f"Inference input changed: {key}")
    xy = np.asarray(raw["uv_px"], dtype=float).copy()
    valid = np.asarray(raw["visible"], dtype=bool).copy()
    times = np.asarray(raw["timestamp_seconds"], dtype=float)
    count, points = len(times), len(document["points"])
    if (xy.shape != (count, points, 2) or valid.shape != (count, points)
            or count < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid track dimensions or timestamps")
    ids = [point["id"] for point in document["points"]]
    reasons = np.full(valid.shape, "model_or_flow_rejected", dtype=object)
    reasons[valid] = "tracked"
    inside = (np.isfinite(xy).all(axis=2) & (xy >= 0).all(axis=2)
              & (xy < np.asarray(document["image_size"])).all(axis=2))
    valid &= inside
    reasons[~inside] = "outside_image_or_nonfinite"
    for field in ("corrections", "checks"):
        if any(item["frame"] >= count for item in document[field]):
            raise ValueError(f"{field} reference a missing frame")
        for item in document[field]:
            if "source_seconds" in item and abs(times[item["frame"]] - item["source_seconds"]) > .001:
                raise ValueError("Manual label timestamp does not match its sequential frame ID")
    for item in document["corrections"]:
        frame, point = item["frame"], ids.index(item["point"])
        xy[frame, point] = item["uv_px"]
        valid[frame, point] = True
        reasons[frame, point] = "manual_correction"
    for item in document["invalid_intervals"]:
        if item["end_frame"] >= count:
            raise ValueError("Visibility interval references a missing frame")
        interval = slice(item["start_frame"], item["end_frame"] + 1)
        point = ids.index(item["point"])
        valid[interval, point] = False
        reasons[interval, point] = item["reason"]
    events = []
    for item in document["events"]:
        if item["end_frame"] >= count:
            raise ValueError("Event references a missing frame")
        events.append({**item, "start_seconds": float(times[item["start_frame"]]),
                       "end_seconds": float(times[item["end_frame"]])})
    return xy, valid, reasons, times, events


def check_errors(document, xy, valid):
    """Score only reserved labels, reporting rejected checks as missing coverage."""
    ids = [point["id"] for point in document["points"]]
    results = []
    for item in document["checks"]:
        frame, point = item["frame"], ids.index(item["point"])
        error = float(np.linalg.norm(xy[frame, point] - item["uv_px"])) if valid[frame, point] else None
        results.append({**item, "error_px": error, "usable": bool(valid[frame, point])})
    errors = [item["error_px"] for item in results if item["usable"]]
    return {"observations": results, "total": len(results), "usable": len(errors),
            "rms_px": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "max_px": max(errors) if errors else None,
            "scope": "Approximate manual development checks, not independent physical ground truth."}


def render(video, output, document, xy, valid, times, events):
    """Stream the crop to a CFR review movie; original timestamps stay on-screen."""
    cv2.setNumThreads(1)
    roi = document["roi_xyxy"]
    size = (960, round((roi[3] - roi[1]) * 960 / (roi[2] - roi[0])))
    # MPEG-4 requires even dimensions; pad instead of silently cropping a row.
    encoded_size = (size[0], size[1] + size[1] % 2)
    fps = (len(times) - 1) / (times[-1] - times[0])
    writer = cv2.VideoWriter(str(output / "tracking_review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, encoded_size)
    if not writer.isOpened():
        raise RuntimeError("Cannot open review video encoder")
    samples = set(np.linspace(0, len(times)-1, 12, dtype=int))
    tiles, decoded = [], 0
    try:
        for frame, seconds, bgr in frames(video, roi, size[0]):
            if frame >= len(times) or abs(seconds-times[frame]) > .001:
                raise ValueError("Review video and tracks are not frame-aligned")
            positions = to_local(xy[frame], roi, size)
            for point, record in enumerate(document["points"]):
                if not valid[frame, point]:
                    continue  # Never draw an occluded prediction as an observation.
                centre = tuple(np.rint(positions[point]).astype(int))
                colour = (40, 230, 40) if record["object"] == "carton" else (255, 180, 40)
                cv2.circle(bgr, centre, 5, colour, 2, cv2.LINE_AA)
                cv2.putText(bgr, record["id"], (centre[0]+7, centre[1]-5), cv2.FONT_HERSHEY_SIMPLEX, .5, colour, 1, cv2.LINE_AA)
            phase = ", ".join(event["name"] for event in events if event["start_frame"] <= frame <= event["end_frame"])
            missing = ",".join(p["id"] for p, good in zip(document["points"], valid[frame]) if not good)
            cv2.rectangle(bgr, (0, 0), (size[0], 96), (25, 25, 25), -1)
            lines = [f"Frame {frame} | source {seconds:.3f}s | {phase}",
                     f"Missing/rejected: {missing or 'none'}",
                     "2D observations only | metric calibration NOT accepted"]
            for row, line in enumerate(lines):
                cv2.putText(bgr, line, (12, 25+28*row), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
            if encoded_size[1] != size[1]:
                bgr = cv2.copyMakeBorder(bgr, 0, 1, 0, 0, cv2.BORDER_CONSTANT)
            writer.write(bgr)
            if frame in samples:
                tiles.append(cv2.resize(bgr, (480, encoded_size[1]//2)))
            decoded += 1
    finally:
        writer.release()
    if decoded != len(times):
        raise ValueError("Review video ended before tracks")
    while len(tiles) < 12:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[i:i+3], axis=1) for i in range(0, 12, 3)], axis=0)
    if not cv2.imwrite(str(output / "contact_sheet.jpg"), sheet):
        raise RuntimeError("Cannot write contact sheet")
    capture = cv2.VideoCapture(str(output / "tracking_review.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    encoded = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image.shape[1::-1] != encoded_size:
                raise ValueError("Encoded review dimensions changed")
            encoded += 1
    finally:
        capture.release()
    if encoded != decoded:
        raise ValueError(f"Encoded review has {encoded} frames, expected {decoded}")
    return {"encoded_frames": encoded, "fps": fps, "encoded_size": list(encoded_size),
            "timing": "CFR review only; source timestamps in observations.json are authoritative."}


def export(annotations: Path, run: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    document, video = load_annotations(annotations)
    snapshot, _ = load_annotations(run / "input_annotations.json", verify_video=False)
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if not metadata["complete_video"]:
        raise ValueError("Cannot export a partial inference run as complete")
    if metadata["video_sha256"] != document["video_sha256"]:
        raise ValueError("Run metadata refers to a different video")
    if metadata["backend"] == "lucas_kanade":
        for field in ("corrections", "invalid_intervals"):
            if snapshot[field] != document[field]:
                raise ValueError(f"LK {field} changed: rerun tracking to propagate the new validity/seeds")
    with np.load(run / "raw_tracks.npz", allow_pickle=False) as raw:
        xy, valid, reasons, times, events = reviewed_tracks(document, raw, snapshot)
    if metadata["frame_count"] != len(times) or metadata["point_ids"] != [p["id"] for p in document["points"]]:
        raise ValueError("Run metadata does not match tracks")
    output.mkdir(parents=True)
    copyfile(annotations, output / "annotations.json")
    observations = []
    for frame, seconds in enumerate(times):
        observations.append({"frame": frame, "timestamp_seconds": float(seconds), "points": [
            {"id": point["id"], "valid": bool(valid[frame, p]),
             "uv_px": xy[frame, p].tolist() if valid[frame, p] else None,
             "status": reasons[frame, p]} for p, point in enumerate(document["points"])]})
    save_json(output / "observations.json", {"schema_version": 1, "coordinate_space": "original_image_pixels",
              "video_sha256": document["video_sha256"], "annotation_sha256": sha256(annotations),
              "raw_tracks_sha256": sha256(run / "raw_tracks.npz"), "backend": metadata["backend"],
              "metric_reconstruction_accepted": False, "points": document["points"], "frames": observations})
    save_json(output / "events.json", {"events": events, "policy": "Intervals reflect visual timing uncertainty; contact is not force-measured."})
    checks = check_errors(document, xy, valid)
    carton = [i for i, point in enumerate(document["points"]) if point["object"] == "carton"]
    coverage = {point["id"]: float(valid[:, p].mean()) for p, point in enumerate(document["points"])}
    geometry = np.array([document["points"][p]["xyz_m"] for p in carton])
    noncoplanar = 0
    for row in valid[:, carton]:
        selected = geometry[row]
        if len(selected) >= 4 and np.linalg.matrix_rank(selected[1:] - selected[0]) == 3:
            noncoplanar += 1
    summary = {"frame_count": len(times), "backend": metadata["backend"], "valid_fraction": coverage,
               "frames_with_four_carton_points": int((valid[:, carton].sum(axis=1) >= 4).sum()),
               "frames_with_noncoplanar_carton_points": noncoplanar,
               "checks": checks, "metric_reconstruction_accepted": False}
    summary["review_video"] = render(video, output, document, xy, valid, times, events)
    save_json(output / "summary.json", summary)
    rows = "\n".join(f"| {key} | {value:.1%} |" for key, value in coverage.items())
    timing = "\n".join(f"- {e['name']}: {e['start_seconds']:.3f}–{e['end_seconds']:.3f} s. {e['evidence']}" for e in events)
    report = f"""# Reviewed 2D tracking

Backend: {metadata['backend']}. All {len(times)} source frames processed.
No accepted metric 3D pose or contact-force inference is produced.

## Visibility coverage

| Point | Usable fraction |
| --- | ---: |
{rows}

Frames with at least four carton observations: {summary['frames_with_four_carton_points']}/{len(times)}.
Frames whose observed carton corners span three dimensions: {noncoplanar}/{len(times)}.
Four points alone do not establish a reliable 6D pose or noncoplanarity.
Invalid observations are null, not interpolated. Raw backend predictions are retained separately.
Manual correction frames are not used as check labels. Corrections in this exporter affect only
the labelled frame; the LK backend additionally propagates its manually reseeded tracks.

## Reserved development checks

Usable: {checks['usable']}/{checks['total']}; RMS: {checks['rms_px']} px; maximum: {checks['max_px']} px.
These are approximate visual labels, not physical ground truth. Start/end checks alone do not
validate the transport interval; inspect the overlay and retain motion-blur gaps.

## Event windows

{timing}

## Reproduction and limits

Source SHA-256: `{document['video_sha256']}`.
Backend provenance and runtime: `{run.as_posix()}/run.json`.
The movie is a cropped, constant-frame-rate review copy; frame IDs and source timestamps
in observations.json remain authoritative. The original recording is unchanged.
Camera calibration remains provisional and failed screening. These observations support
2D analysis, not a claim of accurate metric reconstruction. Container references describe
a deformable opening in image space, not exact measured 3D landmarks.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations/tracking.json"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.annotations, args.run, args.output), indent=2))


if __name__ == "__main__":
    main()
