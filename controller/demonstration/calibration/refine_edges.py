"""Refine manual corner seeds using nearby image edges, never camera projections.

Only short normal searches around manually identified cuboid edges are allowed.
Occluded, weak, inconsistent, or excessively shifted edges retain their manual
labels. This is image localisation, not a claim of subpixel physical ground truth.
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np


def edge_line(gray: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, float] | None:
    direction = second - first
    length = np.linalg.norm(direction)
    if length < 40:
        return None
    normal = np.array([-direction[1], direction[0]]) / length
    samples = first + np.linspace(.12, .88, 100)[:, None] * direction
    offsets = np.arange(-8., 8.5, .5)
    locations = samples[:, None, :] + offsets[None, :, None] * normal
    # Normal gradient: texture running along the edge should not dominate it.
    before = locations - normal
    after = locations + normal
    def sample(points):
        return cv2.remap(gray, points[:, :, 0].astype(np.float32),
                         points[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    gradient = np.abs(sample(after) - sample(before))
    indices = gradient.argmax(axis=1)
    strength = gradient[np.arange(len(samples)), indices]
    candidates = locations[np.arange(len(samples)), indices]
    # Equality matters: a clean straight edge can have constant contrast.
    keep = strength >= max(3., float(np.percentile(strength, 25)))
    if np.count_nonzero(keep) < 40:
        return None
    line = cv2.fitLine(candidates[keep].astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    fitted_normal = np.array([-line[1], line[0]], dtype=float)
    offset = float(fitted_normal @ line[2:])
    distances = np.abs(candidates[keep] @ fitted_normal - offset)
    if np.median(distances) > 2 or abs(fitted_normal @ normal) < .995:
        return None
    return fitted_normal, offset


def refine_points(gray: np.ndarray, xyz: np.ndarray, uv: np.ndarray) -> np.ndarray:
    incident = [[] for _ in uv]
    for first in range(len(uv)):
        for second in range(first + 1, len(uv)):
            if np.count_nonzero(~np.isclose(xyz[first], xyz[second])) != 1:
                continue
            line = edge_line(gray, uv[first], uv[second])
            if line is not None:
                incident[first].append(line)
                incident[second].append(line)
    refined = uv.copy()
    for index, lines in enumerate(incident):
        if len(lines) >= 2:
            normals = np.array([line[0] for line in lines])
            offsets = np.array([line[1] for line in lines])
            if np.linalg.cond(normals) < 10:
                point = np.linalg.lstsq(normals, offsets, rcond=None)[0]
                if np.linalg.norm(point - uv[index]) <= 10:
                    refined[index] = point
    return refined


def format_annotations(document: dict) -> str:
    """Keep each corner and each dimension vector on one line."""
    text = json.dumps(document, indent=2, allow_nan=False)
    corner = r'\{\n +"xyz_m": [^{}]+\}'
    vector = r'\[\n +[-0-9][0-9eE+., \n-]*\]'
    return re.sub(f"{corner}|{vector}", lambda m: json.dumps(json.loads(m[0])), text) + "\n"


def refine_file(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if source.parent.resolve() != output.parent.resolve():
        raise ValueError("Keep refined annotations beside their source to preserve relative paths.")
    document = json.loads(source.read_text(encoding="utf-8"))
    for view in document["views"]:
        if view["split"] != "train":
            continue
        points = [p for p in view["fit_points"] if not p.get("fixed")]
        if not points:
            continue
        image = cv2.imread(str((source.parent / view["image"]).resolve()), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read {view['image']}")
        # Every pass starts from the manual labels, even on a previously refined file.
        seeds = [p.get("manual_uv_px", p["uv_px"]) for p in points]
        xyz = np.array([p["xyz_m"] for p in points])
        refined = refine_points(image.astype(np.float32), xyz, np.array(seeds))
        for point, seed, pixel in zip(points, seeds, refined):
            point["uv_px"] = pixel.tolist()
            if point["uv_px"] != seed:
                point["manual_uv_px"] = seed
            else:
                point.pop("manual_uv_px", None)
    output.write_text(format_annotations(document), encoding="utf-8")
