"""Check interpolation geometry, holdout isolation and real-data study outputs."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from controller.demonstration.reconstruction.gap_study import METHODS, folds, interpolate, predict, run, runs
from environment.config import ROOT


@pytest.mark.parametrize("method", METHODS)
def test_rigid_endpoints_and_irregular_timestamps(method):
    times = np.array([0., .1, .7, 2.])
    matrices = np.tile(np.eye(4), (4, 1, 1))
    matrices[:, 0, 3] = times
    matrices[:, :3, :3] = Rotation.from_rotvec(np.column_stack(
        [np.zeros(4), np.zeros(4), times])).as_matrix()
    result = interpolate(times, matrices, [0., .4, 2.], method)
    np.testing.assert_allclose(result[[0, 2]], matrices[[0, 3]], atol=1e-12)
    np.testing.assert_allclose(result[:, 0, 3], [0., .4, 2.], atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(result[:, :3, :3]), 1)
    with pytest.raises(ValueError):
        interpolate(times, matrices, [-.1], method)


def test_split_anchors_and_targets_are_disjoint():
    windows = folds([True] * 200, [20, 25, 82])
    used = {}
    for split in ("development", "audit"):
        used[split] = set()
        for w in windows:
            if w["split"] == split:
                target = set(range(w["start"], w["stop"]))
                assert not target.intersection(w["anchors"])
                used[split].update(target.union(w["anchors"]))
    assert not used["development"].intersection(used["audit"])
    assert runs([False, True, True, False, True]) == [(1, 3), (4, 5)]


def test_prediction_never_reads_hidden_poses():
    rows = [{"timestamp_seconds": float(i), "T_camera_carton": None} for i in range(8)]
    for i in (0, 1, 6, 7):
        matrix = np.eye(4)
        matrix[0, 3] = i
        rows[i]["T_camera_carton"] = {"matrix": matrix.tolist()}
    result = predict(rows, [0, 1, 6, 7], [2, 3, 4, 5], "pchip_slerp")
    np.testing.assert_allclose(result[:, 0, 3], [2, 3, 4, 5])


def test_real_study_is_diagnostic_and_preserves_sources(tmp_path):
    config = yaml.safe_load((ROOT / "data/stage4/gap_study.yaml").read_text())
    config["output"] = str(tmp_path / "study")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    output = run(path)
    report = json.loads((output / "study.json").read_text())
    assert report["gap_lengths_frames"] == [20, 25, 82]
    assert report["ready_for_robot_execution"] is False
    assert len(report["actual_gaps"]) == 3
    assert report["validation"]
    assert (output / "REPORT.md").exists()
    with pytest.raises(FileExistsError):
        run(path)
