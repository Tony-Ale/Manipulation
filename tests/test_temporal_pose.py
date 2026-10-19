"""Geometry, leakage, selection and failure contracts for temporal reconstruction."""

from copy import deepcopy
import json

import numpy as np
import pytest
import yaml

from controller.demonstration.reconstruction.pose import cuboid, project
from controller.demonstration.reconstruction.temporal_pose import acceleration_residual, fit_gap, robust_image_residual
from controller.demonstration.reconstruction.temporal_study import choose_weight, load_config, partition, run
from controller.demonstration.calibration.extract import sha256
from environment.config import ROOT


@pytest.fixture
def settings():
    return dict(max_nfev=100, ftol=1e-7, xtol=1e-7, gtol=1e-7, robust_scale_px=5.)


@pytest.fixture
def scene():
    dimensions = [.128, .089, .04]
    camera = (np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]]), np.zeros(5))
    xyz = cuboid(dimensions)
    points = {str(i): p.tolist() for i, p in enumerate(xyz)}
    rows, observations = [], []
    for frame in range(10):
        time = frame / 20
        matrix = np.eye(4)
        matrix[:3, 3] = [.1 * time, .04 * time**2, 1.]
        uv = project(matrix, xyz, camera)
        rows.append(dict(frame=frame, timestamp_seconds=time,
                         pose_valid_for_diagnostics=True,
                         T_camera_carton={"matrix": matrix.tolist()}))
        observations.append({"points": [{"id": str(i), "valid": True, "uv_px": p.tolist()}
                                        for i, p in enumerate(uv)]})
    return rows, observations, points, dimensions, camera


def test_nonuniform_acceleration_quadratic():
    times = np.array([0., .1, .4, .8, 1.])
    corners = np.zeros((5, 8, 3))
    corners[:, :, 0] = times[:, None]**2
    result = acceleration_residual(corners, times, 1., 1.)
    dt = (np.diff(times)[:-1] + np.diff(times)[1:]) / 2
    np.testing.assert_allclose(result[:, :, 0], np.broadcast_to(2 * np.sqrt(dt[:, None] / 8), (3, 8)))
    np.testing.assert_allclose(result[:, :, 1:], 0)


def test_robust_residual_matches_radial_soft_l1():
    error = np.array([[0., 0.], [3., 4.], [300., 400.]])
    result = robust_image_residual(error, 5.)
    np.testing.assert_allclose(np.sum(result**2, axis=1),
                               2 * (np.sqrt(1 + np.sum((error / 5)**2, axis=1)) - 1))


def test_fit_rigid_and_does_not_mutate_sources(scene, settings):
    rows, obs, points, dims, camera = scene
    before = json.dumps([rows, obs])
    poses, diagnostic = fit_gap(rows, obs, points, dims, camera, 2, 8, range(2, 8), .001, settings)
    assert diagnostic["usable_solver_result"]
    assert diagnostic["fitted_corner_observations"] == 48
    np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-12)
    assert np.isfinite(poses).all()
    assert json.dumps([rows, obs]) == before
    np.testing.assert_allclose(poses[:, :3, 3],
                               np.array([r["T_camera_carton"]["matrix"] for r in rows[2:8]])[:, :3, 3], atol=.001)


def test_hidden_pixels_and_poses_cannot_leak(scene, settings):
    rows, obs, points, dims, camera = scene
    first, _ = fit_gap(rows, obs, points, dims, camera, 2, 8, [2, 7], .1, settings)
    changed_rows, changed_obs = deepcopy(rows), deepcopy(obs)
    for frame in range(2, 8):
        changed_rows[frame]["T_camera_carton"] = None
        changed_rows[frame]["pose_valid_for_diagnostics"] = False
        if frame not in (2, 7):
            changed_obs[frame]["points"] = [{"invalid": "must never be read"}]
    second, _ = fit_gap(changed_rows, changed_obs, points, dims, camera, 2, 8, [2, 7], .1, settings)
    np.testing.assert_array_equal(first, second)


def test_no_pixels_still_report_prior_only_fit(scene, settings):
    rows, obs, points, dims, camera = scene
    poses, diagnostic = fit_gap(rows, obs, points, dims, camera, 2, 8, [], .1, settings)
    assert diagnostic["fitted_corner_observations"] == 0
    assert np.isfinite(poses).all()


def test_reject_unbracketed_or_external_fit_frames(scene, settings):
    rows, obs, points, dims, camera = scene
    with pytest.raises(ValueError, match="anchor"):
        fit_gap(rows, obs, points, dims, camera, 0, 8, [], .1, settings)
    with pytest.raises(ValueError, match="belong"):
        fit_gap(rows, obs, points, dims, camera, 2, 8, [0], .1, settings)


def test_partition_disjoint_and_complete():
    split = partition(197, 222, 3)
    flattened = sum(split.values(), [])
    assert sorted(flattened) == list(range(197, 222))
    assert len(flattened) == len(set(flattened))
    assert split["development"][:3] == [197, 198, 199]


def test_selection_excludes_failures_and_ignores_audit():
    records = [{"weight_s3": w, "development": {"corners": 4, "rms_px": error},
                "audit": {"rms_px": audit}, "solver": {"usable_solver_result": success}}
               for w, error, audit, success in [(1, .1, 0, False), (2, 2, 100, True), (3, 3, 0, True)]]
    assert choose_weight(records, [1, 2, 3])[0] == 2
    assert choose_weight(records[:1], [1])[0] is None


@pytest.mark.parametrize("section,key,value", [
    ("solver", "max_nfev", True), ("solver", "ftol", float("nan")),
    ("validation", "weights_s3", [True]), ("validation", "weights_s3", [1, 1]),
    ("validation", "initializations", ["unknown"]),
    ("validation", "holdout_block_frames", 0),
])
def test_config_rejects_invalid_settings(tmp_path, section, key, value):
    config = load_config(ROOT / "data/stage4/temporal_study.yaml")
    config[section][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_config(path)


def test_refuses_overwrite_before_work(tmp_path):
    config = load_config(ROOT / "data/stage4/temporal_study.yaml")
    config["output"] = str(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(FileExistsError):
        run(path)


def test_exhausted_solver_is_not_usable(scene, settings):
    rows, obs, points, dims, camera = scene
    _, diagnostic = fit_gap(rows, obs, points, dims, camera, 2, 8, range(2, 8),
                            .001, {**settings, "max_nfev": 1})
    assert not diagnostic["converged"]
    assert not diagnostic["usable_solver_result"]
    assert diagnostic["termination_status"] == 0


def test_end_to_end_snapshot_and_diagnostic_output(tmp_path, scene):
    rows, obs, points, dimensions, camera = scene
    for i, row in enumerate(obs):
        row.update(frame=i, timestamp_seconds=rows[i]["timestamp_seconds"])
    for row in rows[2:8]:
        row["T_camera_carton"] = None
        row["pose_valid_for_diagnostics"] = False
    observations = {"video_sha256": "synthetic", "frames": obs,
                    "points": [{"id": name, "object": "carton", "xyz_m": xyz}
                               for name, xyz in points.items()]}
    observation_path = tmp_path / "observations.json"
    observation_path.write_text(json.dumps(observations))
    provenance = {"observations_sha256": sha256(observation_path), "video_sha256": "synthetic"}
    trajectory_path = tmp_path / "trajectory.json"
    trajectory_path.write_text(json.dumps({"frames": rows, "provenance": provenance}))
    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_text(json.dumps({"provenance": provenance, "camera": {
        "camera_matrix": camera[0].tolist(), "distortion_coefficients": camera[1].tolist(),
        "carton_dimensions_m": dimensions}}))
    config = load_config(ROOT / "data/stage4/temporal_study.yaml")
    config.update(trajectory=str(trajectory_path), observations=str(observation_path),
                  inputs=str(inputs_path), output=str(tmp_path / "result"))
    config["validation"].update(weights_s3=[.1], holdout_block_frames=1,
                                 initializations=["pchip_slerp"], robust_scale_factors=[1.])
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    before = {p: sha256(p) for p in (trajectory_path, observation_path, inputs_path)}
    report = run(config_path)
    assert report["status"] == "diagnostic_complete"
    assert report["ready_for_robot_execution"] is False
    assert report["solver_summary"]["unusable_fits"] == 0
    assert report["audit"][0]["temporal"]["corners"] == 16
    assert len(report["reconstruction"][0]["frames"]) == 6
    for row in report["reconstruction"][0]["frames"]:
        assert row["solver_usable"] and not row["metric_valid"]
    for name, digest in report["snapshot_sha256"].items():
        assert sha256(tmp_path / "result" / "snapshot" / name) == digest
    assert all(sha256(path) == digest for path, digest in before.items())
    assert (tmp_path / "result" / "REPORT.md").is_file()
