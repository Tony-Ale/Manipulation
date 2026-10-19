"""Regression tests for constrained fitting and fair calibration comparisons."""

from pathlib import Path

import numpy as np
import pytest

from controller.demonstration.calibration.calibration import Camera, project
from controller.demonstration.calibration.geometry import View
from controller.demonstration.calibration.multiface import evaluate_multiface, fit_joint
from controller.demonstration.calibration.refinement_study import (annotation_sensitivity, benchmark_camera, check_exclusion,
                                     choose_candidate, perturb_training, run_study, training_corner_prediction)


@pytest.mark.parametrize("model", ["pinhole", "radial1"])
def test_square_pixel_fit_recovers_known_camera(model):
    expected = Camera(np.array([[600., 0., 315.], [0., 600., 245.], [0., 0., 1.]]),
                      np.array([.08 if model == "radial1" else 0., 0., 0., 0., 0.]), 0., model)
    xyz = np.array([[0, 0, 0], [.128, 0, 0], [.128, .089, 0], [0, .089, 0],
                    [0, 0, .04], [.128, 0, .04]])
    rng = np.random.default_rng(42)
    views = []
    for index in range(10):
        uv = project(xyz, rng.uniform(-.7, .7, 3),
                     np.array([rng.uniform(-.1, 0), rng.uniform(-.1, 0), rng.uniform(.4, .7)]), expected)
        views.append(View(str(index), "train", Path("unused.png"), xyz, uv,
                          np.empty((0, 3)), np.empty((0, 2))))
    camera, details = fit_joint(views, (640, 480), 550., model, "square")
    np.testing.assert_allclose(camera.matrix, expected.matrix, atol=.02)
    np.testing.assert_allclose(camera.distortion, expected.distortion, atol=1e-4)
    assert camera.matrix[0, 0] == camera.matrix[1, 1]
    assert details["aspect"] == "square"
    assert details["training_rms_px"] < .001
    with pytest.raises(ValueError, match="Aspect"):
        fit_joint(views, (640, 480), aspect="unknown")


def test_four_point_pose_escapes_bad_sqpnp_initialisation():
    camera = Camera(np.array([[2842., 0, 2080.], [0, 2982., 977.], [0, 0, 1.]]), np.zeros(5), 0., "test")
    view = View("minimal", "validation", Path("unused.png"),
                np.array([[0, 0, 0], [.128, 0, 0], [0, .04, 0], [0, 0, .089]]),
                np.array([[1165., 1068.], [3001., 1223.], [1151., 1712.], [1264., 811.]]),
                np.array([[.128, .04, 0]]), np.array([[2890., 1780.]]))
    before = evaluate_multiface(view, camera)
    assert before["fit_rms_px"] < 20  # SQPNP alone formerly exceeded 300 px.
    view.check_image_points += 500
    after = evaluate_multiface(view, camera)
    np.testing.assert_array_equal(before["rvec"], after["rvec"])
    np.testing.assert_array_equal(before["tvec_m"], after["tvec_m"])


def test_annotation_noise_is_reproducible_and_does_not_mutate_labels():
    view = View("train", "train", Path("unused"), np.ones((6, 3)), np.ones((6, 2)),
                np.ones((1, 3)), np.ones((1, 2)))
    first = perturb_training([view], 2., np.random.default_rng(7))[0]
    second = perturb_training([view], 2., np.random.default_rng(7))[0]
    np.testing.assert_array_equal(first.image_points, second.image_points)
    np.testing.assert_array_equal(view.image_points, np.ones((6, 2)))
    np.testing.assert_array_equal(first.check_image_points, view.check_image_points)
    assert not np.array_equal(first.image_points, view.image_points)
    with pytest.raises(ValueError, match="sigma"):
        perturb_training([view], 0, np.random.default_rng(7))
    view.split = "validation"
    with pytest.raises(ValueError, match="training"):
        perturb_training([view], 2, np.random.default_rng(7))


def test_benchmark_guard_detects_copied_training_images(tmp_path):
    first, copy, different = [tmp_path / name for name in ("a", "renamed", "b")]
    first.write_bytes(b"same decoded frame")
    copy.write_bytes(first.read_bytes())
    different.write_bytes(b"another frame")
    def view(path):
        return View(path.name, "train", path, np.empty((0, 3)), np.empty((0, 2)),
                    np.empty((0, 3)), np.empty((0, 2)))
    with pytest.raises(ValueError, match="entered camera training"):
        check_exclusion([view(first)], [view(copy)])
    check_exclusion([view(first)], [view(different)])
    with pytest.raises(ValueError, match="Duplicate"):
        check_exclusion([], [view(first), view(copy)])


def test_selection_uses_training_prediction_and_stability_only():
    square = {"sensitivity": {"failures": []}, "fit": {"bound_hit": False}, "quality": {"gates": {
        "focal_span_at_most_10percent": True, "initialisation_focal_span_at_most_1percent": True,
        "all_held_out_depth_checks_at_most_20px": False}}}
    results = {"square": square}
    predictions = {"free": {"rms_px": 10.}, "square": {"rms_px": 8.}}
    assert choose_candidate(predictions, results) == "square"
    square["quality"]["gates"]["all_held_out_depth_checks_at_most_20px"] = True
    assert choose_candidate(predictions, results) == "square"
    predictions["square"]["rms_px"] = 9.5
    assert choose_candidate(predictions, results) == "free"
    predictions["square"]["rms_px"] = 8.
    square["fit"]["bound_hit"] = True
    assert choose_candidate(predictions, results) == "free"


def test_training_prediction_never_reads_reserved_labels():
    camera = Camera(np.array([[600., 0, 320.], [0, 600., 240.], [0, 0, 1.]]), np.zeros(5), 0., "test")
    xyz = np.array([[0, 0, 0], [.128, 0, 0], [.128, .089, 0], [0, .089, 0],
                    [0, 0, .04], [.128, 0, .04]])
    pixels = project(xyz, np.array([.2, -.3, .1]), np.array([-.05, -.04, .6]), camera)
    view = View("train", "train", Path("unused"), xyz, pixels, np.array([[0, .089, .04]]),
                np.array([[100., 100.]]))
    result = {"model": "test", "sensitivity": {"omitted_views": ["train"], "failures": [],
              "parameters_fx_fy_cx_cy": [[600., 600., 320., 240.]], "distortion_coefficients": [[0.] * 5]}}
    before = training_corner_prediction(result, [view])
    view.check_image_points += 10000
    after = training_corner_prediction(result, [view])
    assert before == after
    assert before["count"] == 6
    assert before["rms_px"] < .001


def test_failed_noise_trials_are_recorded_not_silently_dropped(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("Deliberately invalid fit")
    monkeypatch.setattr("controller.demonstration.calibration.refinement_study.fit_joint", fail)
    view = View("train", "train", Path("unused"), np.ones((6, 3)), np.ones((6, 2)),
                np.empty((0, 3)), np.empty((0, 2)))
    result = {"fit": {"aspect": "free"}, "image_size": [640, 480], "camera_matrix": [[600.]]}
    case = annotation_sensitivity(result, [view], 2., 2)
    assert len(case["sensitivity"]["failures"]) == 2
    assert case["sensitivity"]["parameters_fx_fy_cx_cy"] == []


def test_study_refuses_overwrite_before_reading_inputs(tmp_path):
    (tmp_path / "existing").write_text("Preserve this", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_study(Path("absent"), Path("absent"), {}, {}, Path("absent"), tmp_path)


def test_common_benchmark_evaluates_fixed_labels_without_mutating_them(tmp_path):
    import cv2
    camera = Camera(np.array([[600., 0, 320.], [0, 600., 240.], [0, 0, 1.]]), np.zeros(5), 0., "test")
    xyz = np.array([[0, 0, 0], [.128, 0, 0], [.128, .089, 0], [0, .089, 0],
                    [0, 0, .04], [.128, 0, .04]])
    pixels = project(xyz, np.array([.2, -.3, .1]), np.array([-.05, -.04, .6]), camera)
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.zeros((480, 640, 3), dtype=np.uint8))
    views = [View(name, "validation", image, xyz[:5], pixels[:5].copy(), xyz[5:], pixels[5:].copy())
             for name in ("historical", "confirmation_new")]
    result = {"model": "test", "camera_matrix": camera.matrix.tolist(), "image_size": [640, 480],
              "distortion_coefficients": [0.] * 5,
              "sensitivity": {"parameter_min": [600, 600, 320, 240],
                              "parameter_max": [600, 600, 320, 240], "failures": []}}
    comparison = benchmark_camera(result, views, tmp_path / "overlays")
    assert comparison["groups"]["historical"]["max_px"] < .001
    assert comparison["groups"]["confirmation"]["max_px"] < .001
    np.testing.assert_array_equal(views[0].image_points, pixels[:5])
    np.testing.assert_array_equal(views[0].check_image_points, pixels[5:])
    assert len(list((tmp_path / "overlays").glob("*.png"))) == 2
