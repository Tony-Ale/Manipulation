"""Rebuild the recorded task from the pilot's reviewed observations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from controller.demonstration.export_reference import build_reference
from controller.demonstration.graphs.run import run
from controller.demonstration.reconstruction.run import run as reconstruct
from controller.demonstration.reference import prepare_demonstration
from controller.demonstration.tracking import data as tracking_data


@pytest.mark.parametrize("rebuild_poses", [False, True], ids=["published-poses", "numerical-reconstruction"])
def test_reviewed_inputs_rebuild_the_simulation_reference(tmp_path, monkeypatch, rebuild_poses):
    data = Path(__file__).resolve().parents[1] / "data"
    pilot = data / "demonstration"
    def require_no_video(path):
        pytest.fail(f"Rebuilding from recorded observations tried to read {path}")
    monkeypatch.setattr(tracking_data, "sha256", require_no_video)
    poses = pilot / "reconstruction"
    if rebuild_poses:
        poses = tmp_path / "reconstruction"
        summary = reconstruct(pilot / "tracking/observations.json", pilot / "calibration/camera.json",
                              data / "annotations/tracking.json", data / "annotations/container.json",
                              poses, render=False)
        assert summary["diagnostic_valid_frames"] == 324
    output = tmp_path / "graphs"
    run(pilot / "tracking", poses, data / "annotations/keyframes.json",
        output, render=False, source_annotations=data / "annotations/tracking.json")
    raw = (output / "plan.json").read_bytes()
    rebuilt = build_reference(json.loads(raw), hashlib.sha256(raw).hexdigest())
    reference = json.loads((pilot / "reference.json").read_text(encoding="utf-8"))

    assert len(rebuilt["frames"]) == 451
    for key in ("events", "carton_dimensions_m", "container_dimensions_m", "wall_floor_thickness_m"):
        assert rebuilt[key] == reference[key]
    for generated, recorded in zip(rebuilt["graphs"], reference["graphs"], strict=True):
        assert generated["state"] == recorded["state"]
        assert generated["timestamp_seconds"] == recorded["timestamp_seconds"]
        assert generated["nodes"] == recorded["nodes"]
        for edge, original in zip(generated["edges"], recorded["edges"], strict=True):
            for key in ("source", "target", "type", "contact"):
                assert edge.get(key) == original.get(key)
    for new, old in zip(rebuilt["frames"], reference["frames"], strict=True):
        for key in ("frame", "timestamp_seconds", "origin", "metric_valid"):
            assert new[key] == old[key]
        np.testing.assert_allclose(new["T_reference_carton"], old["T_reference_carton"], rtol=0, atol=1e-12)


def test_prepared_motion_nodes_cover_normalized_poses_and_preserve_origins():
    path = Path(__file__).resolve().parents[1] / "data/demonstration/reference.json"
    reference = json.loads(path.read_bytes())
    demo = prepare_demonstration({"demonstration": path})
    assert len(demo.poses) == 451
    source_segments = {}
    for graph in reference["graphs"]:
        motion = next(node for node in graph["nodes"] if node["id"] == "motion")
        for run in motion["runs"]:
            for frame in range(run["start_frame"], run["end_frame"] + 1):
                source_segments[frame] = run["source_segment"]
    for graph, (start, end) in zip(demo.graphs, ((0, 450), (450, 450)), strict=True):
        motion = next(node for node in graph["nodes"] if node["id"] == "motion")
        assert motion["frame_interval_inclusive"] == [start, end]
        assert motion["terminal"] == (start == end)
        assert motion["trajectory_source"] == "demonstration.poses"
        assert motion["reference_frame"] == "approximate_container"
        assert motion["object_frame"] == "carton_bottom_face_centre"
        runs = motion["runs"]
        covered = [(index, run["origin"]) for run in runs
                   for index in range(run["start_frame"], run["end_frame"] + 1)]
        assert covered == [(frame["frame"], frame["origin"]) for frame in reference["frames"][start:end + 1]]
        assert all(run["pose_available"] for run in runs)
        assert all(run["source_segment"] == source_segments[frame] for run in runs
                   for frame in range(run["start_frame"], run["end_frame"] + 1))
        if start == end:
            assert motion["interpolation"] == "none"
        else:
            assert sum(origin == "pchip_slerp_inference" for _, origin in covered) == 127
            assert "PCHIP" in motion["interpolation"] and "SLERP" in motion["interpolation"]
