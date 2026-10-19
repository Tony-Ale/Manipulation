"""Calibration recovery, negative controls, and input/output safety checks."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from controller.demonstration.calibration.calibration import Camera, evaluate, fit, leave_one_out, project, radial_is_monotonic
from controller.demonstration.calibration.extract import extract, sha256
from controller.demonstration.calibration.geometry import View, load_observations, rectangle
from controller.demonstration.calibration.run import quality_checks, run


@pytest.fixture
def synthetic():
    camera = Camera(np.array([[580., 0, 320], [0, 590., 240], [0, 0, 1]]),
                    np.zeros(5), 0., "pinhole")
    points = rectangle(.128, .089)
    check = np.array([[0., .089, .04], [.128, .089, .04]], dtype=np.float32)
    rng = np.random.default_rng(42)
    views = []
    for index in range(12):
        rotation = rng.uniform(-.6, .6, 3)
        translation = np.array([rng.uniform(-.12, .02), rng.uniform(-.10, .02),
                                rng.uniform(.45, .8)])
        views.append(View(f"view_{index:02d}", "train" if index < 9 else "validation",
                          Path(f"view_{index:02d}.png"), points.copy(),
                          project(points, rotation, translation, camera).astype(np.float32),
                          check.copy(), project(check, rotation, translation, camera).astype(np.float32)))
    return camera, views


def test_recovers_known_intrinsics(synthetic):
    expected, views = synthetic
    recovered = fit(views[:9], (640, 480))
    np.testing.assert_allclose(recovered.matrix, expected.matrix, atol=.02)
    assert recovered.training_rms < .001
    for view in views[9:]:
        result = evaluate(view, recovered)
        assert result["face_rms_px"] < .001
        assert max(result["independent_errors_px"]) < .01


def test_validation_views_cannot_enter_fit(synthetic):
    with pytest.raises(ValueError, match="training views"):
        fit(synthetic[1], (640, 480))


def test_independent_points_do_not_affect_pose(synthetic):
    camera, views = synthetic
    view = views[-1]
    before = evaluate(view, camera)
    view.check_image_points += 100
    after = evaluate(view, camera)
    np.testing.assert_array_equal(before["rvec"], after["rvec"])
    np.testing.assert_array_equal(before["tvec_m"], after["tvec_m"])
    assert min(after["independent_errors_px"]) > 140


def test_quality_gate_rejects_bad_depth_even_with_good_face_fit(synthetic):
    camera, views = synthetic
    sensitivity = leave_one_out(views[:9], (640, 480), "pinhole")
    results = [evaluate(view, camera) for view in views]
    assert quality_checks(camera, (640, 480), results, sensitivity)["passed"]
    results[-1]["independent_errors_px"][0] = 100
    assert not quality_checks(camera, (640, 480), results, sensitivity)["passed"]


def test_nonmonotonic_distortion_is_rejected(synthetic):
    camera, _ = synthetic
    assert radial_is_monotonic(camera, (640, 480))
    camera.distortion[0] = -2
    assert not radial_is_monotonic(camera, (640, 480))


@pytest.mark.parametrize("dimensions", [(0, 1), (-1, 1), (float("nan"), 1)])
def test_invalid_dimensions(dimensions):
    with pytest.raises(ValueError):
        rectangle(*dimensions)


def write_annotations(path, views, source):
    document = {"schema_version": 1, "image_size": [640, 480],
                "source_video": str(source), "source_sha256": sha256(source),
                "camera": {"same_lens_zoom_manual_focus_for_pilot": "Confirmed by user"},
                "views": []}
    for view in views:
        document["views"].append({
            "id": view.name, "split": view.split, "image": str(view.image),
            "face_size_m": [.128, .089], "corners_px": view.image_points.tolist(),
            "check_points": [{"xyz_m": xyz.tolist(), "uv_px": uv.tolist()}
                             for xyz, uv in zip(view.check_object_points, view.check_image_points)]})
    path.write_text(json.dumps(document), encoding="utf-8")
    return document


def test_loader_rejects_bad_corner_order(tmp_path, synthetic):
    source = tmp_path / "source.bin"
    source.write_bytes(b"synthetic")
    path = tmp_path / "observations.json"
    document = write_annotations(path, synthetic[1], source)
    document["views"][0]["corners_px"].reverse()
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="clockwise"):
        load_observations(path)


def test_overwrite_guard_precedes_processing(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(Path("missing.json"), Path("missing.mp4"), output)
    with pytest.raises(FileExistsError):
        extract(Path("missing.mp4"), output, [0.])
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_end_to_end_and_source_change_guard(tmp_path, synthetic):
    _, views = synthetic
    source = tmp_path / "capture.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    assert writer.isOpened()
    frame = np.full((480, 640, 3), 200, dtype=np.uint8)
    try:
        for _ in range(3):
            writer.write(frame)
    finally:
        writer.release()
    manifest = extract(source, tmp_path / "frames", [0., .1])
    assert manifest["sha256"] == sha256(source)
    assert len(manifest["frames"]) == 2
    for view in views:
        view.image = tmp_path / view.image
        assert cv2.imwrite(str(view.image), frame)
    path = tmp_path / "observations.json"
    document = write_annotations(path, views, source)
    result = run(path, source, tmp_path / "result")
    assert result["ready_for_metric_reconstruction"]
    assert (tmp_path / "result" / "REPORT.md").is_file()
    assert len(list((tmp_path / "result" / "overlays").glob("*.png"))) == 12
    assert json.loads((tmp_path / "result" / "camera.json").read_text())["provenance"]["pilot_sha256"] == sha256(source)
    document["source_sha256"] = "incorrect"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        run(path, source, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()
