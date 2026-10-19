"""A bounded natural-feature experiment on the printed, measured carton face.

SIFT matches are split before homography fitting. Reserved texture matches and
the original geometric corners check predictions. Invisible points are never
invented. The settings and source hashes are saved before the experiment starts.
"""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from controller.demonstration.calibration.extract import sha256
from controller.demonstration.tracking.data import save_json
from controller.demonstration.reconstruction.pose import project, transform
from environment.config import ROOT, UniqueLoader


def assess_matches(xy, target, feature_ids, face, settings):
    """Fit only development correspondences; require coverage and held-out fit."""
    audit = np.asarray(feature_ids) % 5 == 0
    if np.sum(~audit) < settings["minimum_inliers"] or np.sum(audit) < settings["minimum_audit_matches"]:
        return None
    homography, mask = cv2.findHomography(xy[~audit], target[~audit], cv2.RANSAC,
                                         settings["ransac_px"])
    if homography is None or mask is None:
        return None
    inliers = np.flatnonzero(~audit)[mask.ravel().astype(bool)]
    if len(inliers) < settings["minimum_inliers"]:
        return None
    projected = cv2.perspectiveTransform(xy[audit, None].astype(np.float64), homography)[:, 0]
    rms = float(np.sqrt(np.mean(np.sum((projected - target[audit])**2, axis=1))))
    coverage = float(cv2.contourArea(cv2.convexHull(xy[inliers].astype(np.float32))) / cv2.contourArea(face.astype(np.float32)))
    return homography, inliers, {"audit_matches": int(audit.sum()), "inliers": len(inliers),
                                 "audit_rms_px": rms, "face_coverage": coverage,
                                 "image_check_passed": rms <= settings["audit_rms_px"]
                                 and coverage >= settings["minimum_face_coverage"]}


def pose_hypotheses(xyz, uv, camera, settings):
    """Keep planar ambiguity explicit; task outcomes never select a branch."""
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        xyz.astype(np.float64), uv.astype(np.float64), camera[0], camera[1], flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    if ok:
        for rotation, translation in zip(rotations, translations):
            matrix = transform(rotation, translation)
            if np.any((xyz @ matrix[:3, :3].T + matrix[:3, 3])[:, 2] <= 0):
                continue
            rms = float(np.sqrt(np.mean(np.sum((project(matrix, xyz, camera) - uv)**2, axis=1))))
            candidates.append((rms, matrix))
    candidates.sort(key=lambda x: x[0])
    if not candidates:
        return None, {"pose_available": False}
    ambiguous = False
    details = {"pose_available": True, "fit_rms_px": candidates[0][0], "branches": len(candidates)}
    if len(candidates) > 1:
        first, second = candidates[0][1], candidates[1][1]
        angle = float(np.rad2deg(Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()))
        displacement = float(np.linalg.norm(first[:3, 3] - second[:3, 3]))
        ambiguous = (candidates[1][0] - candidates[0][0] < settings["branch_margin_px"]
                     and (angle > settings["branch_rotation_deg"] or displacement > settings["branch_translation_m"]))
        details.update(branch_rotation_deg=angle, branch_translation_m=displacement)
    details["ambiguous"] = ambiguous
    return candidates[0][1], details


def run(config_path):
    config = yaml.load(Path(config_path).read_text(), Loader=UniqueLoader)
    if set(config) != {"schema_version", "video", "observations", "camera_inputs", "output",
                       "reference_frames", "test_intervals", "control_frames", "roi", "matching"} or config["schema_version"] != 1:
        raise ValueError("Unexpected texture-test configuration")
    settings = config["matching"]
    expected = {"features", "ratio", "ransac_px", "minimum_inliers", "minimum_audit_matches",
                "audit_rms_px", "minimum_face_coverage", "corner_rms_px", "branch_margin_px",
                "branch_rotation_deg", "branch_translation_m"}
    if set(settings) != expected or any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in settings.values()):
        raise ValueError("Invalid matching settings")
    paths = {key: ROOT / config[key] for key in ("video", "observations", "camera_inputs")}
    obs = json.loads(paths["observations"].read_text())
    inputs = json.loads(paths["camera_inputs"].read_text())
    hashes = {k: sha256(p) for k, p in paths.items()}
    if hashes["video"] != obs["video_sha256"] or hashes["observations"] != inputs["provenance"]["observations_sha256"]:
        raise ValueError("Source fingerprint mismatch")
    camera = (np.array(inputs["camera"]["camera_matrix"]), np.array(inputs["camera"]["distortion_coefficients"]))
    points = {p["id"]: p["xyz_m"] for p in obs["points"] if p["object"] == "carton"}
    wanted = set(config["control_frames"] + config["reference_frames"])
    for a, b in config["test_intervals"]:
        wanted.update(range(a, b + 1))
    if min(wanted) < 0 or max(wanted) >= len(obs["frames"]):
        raise ValueError("Requested frame is outside source")
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "protocol.json", {"config": config, "source_sha256": hashes,
              "status": "started", "policy": "One feature pipeline, fixed settings, held-out texture and geometric checks; no success-based tuning."})
    shutil.copy2(__file__, output / "texture_test.py")
    x0, y0, x1, y1 = config["roi"]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    capture = cv2.VideoCapture(str(paths["video"]))
    images = {}
    try:
        for index in range(max(wanted) + 1):
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Video ended at frame {index}")
            if index in wanted:
                images[index] = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    finally:
        capture.release()
    sift = cv2.SIFT_create(nfeatures=settings["features"])
    references = []
    for index in config["reference_frames"]:
        visible = {p["id"]: p["uv_px"] for p in obs["frames"][index]["points"] if p["valid"]}
        face = np.array([visible[name] for name in ("A", "B", "C", "D")], dtype=np.float32) - [x0, y0]
        mask = np.zeros_like(images[index])
        cv2.fillConvexPoly(mask, face.astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
        keypoints, descriptors = sift.detectAndCompute(images[index], mask)
        coordinates = np.array([p.pt for p in keypoints], dtype=np.float32)
        metric = np.array([points[name][:2] for name in ("A", "B", "C", "D")], dtype=np.float32)
        mapping = cv2.getPerspectiveTransform(face.astype(np.float32), metric)
        references.append((index, face, coordinates, descriptors, mapping))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    records = []
    for index in sorted(wanted - set(config["reference_frames"])):
        keypoints, descriptors = sift.detectAndCompute(images[index], None)
        candidates = []
        for reference, face, coordinates, source_descriptors, mapping in references:
            if descriptors is None or source_descriptors is None:
                continue
            matches = matcher.knnMatch(source_descriptors, descriptors, k=2)
            good = [a for pair in matches if len(pair) == 2 for a, b in [pair]
                    if a.distance < settings["ratio"] * b.distance]
            # A target feature cannot represent two different object features.
            good = list({m.trainIdx: m for m in sorted(good, key=lambda m: m.distance, reverse=True)}.values())
            ids = np.array([m.queryIdx for m in good], dtype=int)
            target = np.array([keypoints[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 2)
            check = assess_matches(coordinates[ids], target, ids, face, settings)
            if check is None:
                continue
            homography, inliers, quality = check
            xy = cv2.perspectiveTransform(coordinates[ids[inliers], None], mapping)[:, 0]
            xyz = np.column_stack([xy, np.zeros(len(xy))])
            pose, details = pose_hypotheses(xyz, target[inliers] + [x0, y0], camera, settings)
            quality.update(details)
            visible = [p for p in obs["frames"][index]["points"] if p["valid"] and p["id"] in points]
            corner_error = None
            if pose is not None and visible:
                projected = project(pose, [points[p["id"]] for p in visible], camera)
                corner_error = float(np.sqrt(np.mean(np.sum((projected - np.array([p["uv_px"] for p in visible]))**2, axis=1))))
            passed = (quality["image_check_passed"] and pose is not None and not details.get("ambiguous", True)
                      and corner_error is not None and corner_error <= settings["corner_rms_px"])
            candidates.append({"reference_frame": reference, **quality, "corner_rms_px": corner_error,
                               "accepted": bool(passed), "T_camera_carton": pose.tolist() if pose is not None else None})
        # Image checks rank only eligible estimates. No downstream outcome is read.
        eligible = [c for c in candidates if c["accepted"]]
        best = min(eligible, key=lambda c: c["audit_rms_px"]) if eligible else None
        records.append({"frame": index, "accepted": best is not None, "selected": best, "candidates": candidates})
        if index % 20 == 0:
            print(f"Texture frame {index}: {'accepted' if best else 'unsupported'}", flush=True)
    gap_frames = {i for a, b in config["test_intervals"] for i in range(a, b + 1)}
    report = {"status": "complete", "config": config, "source_sha256": hashes, "frames": records,
              "accepted_gap_frames": [r["frame"] for r in records if r["accepted"] and r["frame"] in gap_frames],
              "metric_valid": False, "interpretation": "Conditional image-supported face poses; mapping and frozen camera remain uncertain. No extra experiment is scheduled."}
    save_json(output / "result.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/stage3/texture_test.yaml")
    result = run(parser.parse_args().config)
    print(f"Accepted {len(result['accepted_gap_frames'])} of 127 gap frames")
