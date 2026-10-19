"""Known-camera recovery and negative controls for multi-face calibration."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from controller.demonstration.calibration.calibration import Camera, project
from controller.demonstration.calibration.extract import sha256
from controller.demonstration.calibration.geometry import View
from controller.demonstration.calibration.multiface import evaluate_multiface, fit_joint, load_multiface, solve_pose
from controller.demonstration.calibration.run_multiface import run


@pytest.fixture
def scene():
    camera = Camera(np.array([[600., 0., 320.], [0., 590., 240.], [0., 0., 1.]]),
                    np.zeros(5), 0., "synthetic")
    corners = np.array([[0, 0, 0], [.128, 0, 0], [.128, .089, 0], [0, .089, 0],
                        [0, 0, .04], [.128, 0, .04], [.128, .089, .04], [0, .089, .04]])
    rng = np.random.default_rng(19)
    views = []
    for index in range(10):
        rotation = rng.uniform(-.65, .65, 3)
        translation = np.array([rng.uniform(-.1, .02), rng.uniform(-.1, .01), rng.uniform(.45, .8)])
        pixels = project(corners, rotation, translation, camera)
        views.append(View(f"frame_{index}", "train" if index < 7 else "validation", Path(f"{index}.png"),
                          corners[:6].copy(), pixels[:6].copy(), corners[6:].copy(), pixels[6:].copy()))
    return camera, views


def test_joint_fit_recovers_camera_and_checks(scene):
    expected, views = scene
    camera, details = fit_joint(views[:7], (640, 480), 500.)
    np.testing.assert_allclose(camera.matrix, expected.matrix, atol=.01)
    assert details["training_rms_px"] < .001
    assert not details["bound_hit"]
    for view in views[7:]:
        assert max(evaluate_multiface(view, camera)["check_errors_px"]) < .01


def test_check_labels_cannot_influence_pose_or_intrinsics(scene):
    camera, views = scene
    before_pose = solve_pose(views[0], camera)
    before, _ = fit_joint(views[:7], (640, 480), 500.)
    for view in views:
        view.check_image_points += 100
    after_pose = solve_pose(views[0], camera)
    after, _ = fit_joint(views[:7], (640, 480), 500.)
    np.testing.assert_array_equal(before.matrix, after.matrix)
    np.testing.assert_array_equal(before_pose[0], after_pose[0])
    assert min(evaluate_multiface(views[-1], camera)["check_errors_px"]) > 140


def test_validation_cannot_enter_joint_fit(scene):
    with pytest.raises(ValueError, match="training views"):
        fit_joint(scene[1], (640, 480), 500.)


def test_all_planar_dataset_is_rejected(scene):
    _, views = scene
    for view in views:
        view.object_points = view.object_points[:4]
        view.image_points = view.image_points[:4]
    with pytest.raises(ValueError, match="non-coplanar"):
        fit_joint(views[:7], (640, 480), 500.)


def annotation_document(views, source):
    def points(xyz, uv):
        return [{"xyz_m": p.tolist(), "uv_px": q.tolist()} for p, q in zip(xyz, uv)]
    return {"schema_version": 2, "image_size": [640, 480], "source_video": str(source),
            "source_sha256": sha256(source), "carton_dimensions_m": [.128, .089, .04],
            "camera": {"same_lens_zoom_manual_focus_for_pilot": "Confirmed by user"},
            "policy": "Synthetic independent checks", "views": [
                {"id": v.name, "split": v.split, "image": str(v.image),
                 "axis_dimensions_m": [.128, .089, .04],
                 "fit_points": points(v.object_points, v.image_points),
                 "check_points": points(v.check_object_points, v.check_image_points)} for v in views]}


def test_loader_rejects_corner_leakage_and_changed_dimensions(tmp_path, scene):
    source = tmp_path / "source"
    source.write_bytes(b"source")
    path = tmp_path / "annotations.json"
    document = annotation_document(scene[1], source)
    document["views"][0]["check_points"][0] = document["views"][0]["fit_points"][0]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        load_multiface(path)
    document = annotation_document(scene[1], source)
    document["views"][0]["axis_dimensions_m"][0] = .13
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="measured"):
        load_multiface(path)


def test_multiface_pipeline_and_overwrite_guard(tmp_path, scene):
    _, views = scene
    source = tmp_path / "source.avi"
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    assert writer.isOpened()
    try:
        writer.write(frame)
        writer.write(frame)
    finally:
        writer.release()
    for view in views:
        view.image = tmp_path / view.image
        assert cv2.imwrite(str(view.image), frame)
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(annotation_document(views, source)), encoding="utf-8")
    result = run(path, source, tmp_path / "result")
    assert result["ready_for_metric_reconstruction"]
    assert result["provenance"]["pilot_sha256"] == sha256(source)
    assert len(list((tmp_path / "result" / "overlays").glob("*.png"))) == 10
    with pytest.raises(FileExistsError):
        run(path, source, tmp_path / "result")


def test_radial_model_recovers_known_distortion(scene):
    camera, views = scene
    distorted = Camera(camera.matrix.copy(), np.array([.12, 0., 0., 0., 0.]), 0., "radial1")
    for view in views:
        rotation, translation = solve_pose(view, camera)
        view.image_points = project(view.object_points, rotation, translation, distorted)
        view.check_image_points = project(view.check_object_points, rotation, translation, distorted)
    recovered, details = fit_joint(views[:7], (640, 480), 500., "radial1")
    np.testing.assert_allclose(recovered.matrix, camera.matrix, atol=.02)
    np.testing.assert_allclose(recovered.distortion, distorted.distortion, atol=1e-4)
    assert details["training_rms_px"] < .001
    assert max(evaluate_multiface(views[-1], recovered)["check_errors_px"]) < .01


def test_edge_refinement_uses_image_evidence():
    from controller.demonstration.calibration.refine_edges import refine_points
    from controller.demonstration.calibration.geometry import rectangle
    image = np.zeros((200, 220), dtype=np.float32)
    image[50:151, 50:171] = 200
    truth = np.array([[49.5, 49.5], [170.5, 49.5], [170.5, 150.5], [49.5, 150.5]])
    seeds = truth + np.array([3., 2.])
    refined, audit = refine_points(image, rectangle(.128, .089), seeds)
    assert np.mean(np.linalg.norm(refined - truth, axis=1)) < 1.5
    assert all(point["accepted"] for point in audit)
    unchanged, audit = refine_points(np.zeros_like(image), rectangle(.128, .089), seeds)
    np.testing.assert_array_equal(unchanged, seeds)
    assert not any(point["accepted"] for point in audit)


def test_pilot_sensitivity_handles_integer_pixels_and_no_extra_corners(tmp_path, scene):
    from controller.demonstration.calibration.diagnostics import pilot_sensitivity
    camera, views = scene
    source = tmp_path / "pilot.bin"
    source.write_bytes(b"pilot")
    image = tmp_path / "image.png"
    assert cv2.imwrite(str(image), np.zeros((480, 640, 3), dtype=np.uint8))
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps({
        "image_size": [640, 480], "source_video": str(source), "carton_dimensions_m": [.128, .089, .04],
        "policy": "synthetic sensitivity, not metric ground truth", "views": [
            {"id": "pilot", "image": str(image), "corners_px": np.rint(views[0].image_points[:4]).astype(int).tolist(),
             "fit_extra": [], "check_points": []}]}), encoding="utf-8")
    result = {"image_size": [640, 480], "camera_matrix": camera.matrix.tolist(),
              "distortion_coefficients": camera.distortion.tolist(), "model": "pinhole",
              "provenance": {"pilot_sha256": sha256(source)},
              "sensitivity": {"parameters_fx_fy_cx_cy": [[600., 590., 320., 240.]],
                              "distortion_coefficients": [camera.distortion.tolist()]}}
    diagnostic = pilot_sensitivity(result, path, tmp_path)
    assert diagnostic["camera_variants"] == 2
    assert diagnostic["views"][0]["max_pairwise_center_distance_mm"] < .001
    assert (tmp_path / "pilot.png").is_file()


def test_additional_source_hash_is_verified_before_fitting(tmp_path, scene):
    source = tmp_path / "source.bin"
    source.write_bytes(b"source")
    extra = tmp_path / "extra.bin"
    extra.write_bytes(b"extra")
    document = annotation_document(scene[1], source)
    document["additional_sources"] = [{"source_video": str(extra), "source_sha256": "wrong"}]
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="Additional source"):
        run(path, source, tmp_path / "result")
