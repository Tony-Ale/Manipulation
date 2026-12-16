"""Apply the reviewed pilot gap-filling method to a task plan for simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from controller.warp import check_transform
from .graphs.model import validate_plan
from .graphs.run import validate_trajectory


def _interpolate_poses(times, poses, query):
    """Fill missing camera poses between observations using PCHIP and SLERP."""
    if (times.ndim != 1 or len(times) < 2 or poses.shape != (len(times), 4, 4)
            or query.ndim != 1 or not all(np.isfinite(x).all() for x in (times, poses, query))
            or np.any(np.diff(times) <= 0) or np.any(query < times[0]) or np.any(query > times[-1])):
        raise ValueError("Invalid interpolation inputs or extrapolation requested")
    rotations = poses[:, :3, :3]
    if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3))
            or not np.allclose(np.linalg.det(rotations), 1)
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])):
        raise ValueError("Anchors must be rigid transforms")

    result = np.tile(np.eye(4), (len(query), 1, 1))
    result[:, :3, 3] = PchipInterpolator(times, poses[:, :3, 3], axis=0, extrapolate=False)(query)
    result[:, :3, :3] = Slerp(times, Rotation.from_matrix(rotations))(query).as_matrix()
    return result


def build_reference(plan, plan_hash):
    rows = plan["trajectory"]
    validate_trajectory(rows)
    validate_plan(plan)
    observed = np.array([row["pose_valid_for_diagnostics"] for row in rows])
    if not (observed[0] and observed[-1]):
        raise ValueError("The first and last poses must be observed to fill gaps without extrapolation")

    times = np.array([row["timestamp_seconds"] for row in rows])
    poses = np.empty((len(rows), 4, 4))
    poses[observed] = [row["T_camera_carton"]["matrix"] for row in rows if row["pose_valid_for_diagnostics"]]
    if not observed.all():
        poses[~observed] = _interpolate_poses(times[observed], poses[observed], times[~observed])

    # Interpolate in camera coordinates, then express the motion relative to the fixed container.
    first_in_container = rows[0]["T_container_carton_approximate"]
    if first_in_container is None:
        raise ValueError("The first pose must locate the carton relative to the container")
    camera_from_container = poses[0] @ np.linalg.inv(check_transform(first_in_container["matrix"]))
    relative_poses = np.linalg.inv(camera_from_container) @ poses
    objects = {node["id"]: node for node in plan["graphs"][0]["nodes"]}
    return {
        "schema_version": 1, "status": "frozen_simulation_reference", "metric_valid": False,
        "source_sha256": {"plan": plan_hash, "trajectory": plan["provenance"]["trajectory_sha256"]},
        "selection": "Observed camera poses with PCHIP translation and SLERP rotation across gaps.",
        "events": plan["events"], "graphs": plan["graphs"],
        "carton_dimensions_m": objects["carton"]["dimensions_m"],
        "container_dimensions_m": objects["container"]["inside_dimensions_m"],
        "wall_floor_thickness_m": objects["container"]["wall_floor_thickness_m"],
        "frames": [
            {"frame": row["frame"], "timestamp_seconds": row["timestamp_seconds"],
             "T_reference_carton": pose.tolist(), "metric_valid": False,
             "origin": "raw_image_pose_estimate" if valid else "pchip_slerp_inference"}
            for row, pose, valid in zip(rows, relative_poses, observed, strict=True)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    reference = build_reference(json.loads(raw), hashlib.sha256(raw).hexdigest())
    contents = json.dumps(reference, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(contents)


if __name__ == "__main__":
    main()
