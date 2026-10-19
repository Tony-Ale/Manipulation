"""Synthetic ground-truth tests; they do not certify the real video's geometry."""

import copy
import json

import cv2
import numpy as np
import pytest

from controller.demonstration.calibration.extract import sha256
from controller.demonstration.tracking.data import save_json
from controller.demonstration.reconstruction.pose import (Gates, apply, cuboid, inverse, project, rotation_distance,
                         screen_motion, smooth, solve, transform)
from controller.demonstration.reconstruction.run import run, validate_camera


@pytest.fixture
def scene():
    camera = (np.array([[1100.,0,640],[0,1120,360],[0,0,1]]),np.zeros(5))
    matrix = transform(np.array([.4,-.3,.1]),np.array([-.05,-.03,.8]))
    return camera, matrix, cuboid([.128,.089,.04])


def test_transform_conventions(scene):
    _,matrix,xyz = scene
    np.testing.assert_allclose(inverse(matrix) @ matrix,np.eye(4),atol=1e-12)
    np.testing.assert_allclose(apply(inverse(matrix),apply(matrix,xyz)),xyz,atol=1e-12)
    assert rotation_distance(matrix,matrix) < 1e-8


@pytest.mark.parametrize("indices", [[0,1,2,3,7,6],[0,3,7,6],[0,1,2,3]])
def test_recover_known_pose(scene,indices):
    camera,matrix,xyz = scene
    xyz = xyz[indices]
    fit = solve(xyz,project(matrix,xyz,camera),camera)
    assert fit["valid"], fit
    np.testing.assert_allclose(fit["matrix"],matrix,atol=1e-5)
    assert fit["rms_px"] < 1e-5


def test_outlier_consensus(scene):
    camera,matrix,xyz = scene
    xyz = xyz[[0,1,2,3,7,6]]
    uv = project(matrix,xyz,camera)
    uv[-1] += [90,-80]
    fit = solve(xyz,uv,camera)
    assert fit["valid"]
    assert fit["inliers"] == [0,1,2,3,4]
    np.testing.assert_allclose(fit["matrix"],matrix,atol=1e-5)


def test_insufficient_and_degenerate_points(scene):
    camera,matrix,xyz = scene
    assert solve(xyz[:3],project(matrix,xyz[:3],camera),camera)["reason"] == "insufficient_points"
    line = np.array([[0,0,0],[.1,0,0],[.2,0,0],[.3,0,0]])
    assert solve(line,project(matrix,line,camera),camera)["reason"] == "degenerate_geometry"
    with pytest.raises(ValueError):
        solve(xyz[:4],[[np.nan,0]]*4,camera)


def test_distant_planar_ambiguity_is_not_silently_accepted(scene):
    camera,_,xyz = scene
    matrix = transform(np.array([.3,.2,0.]),np.array([0.,0.,4.]))
    fit = solve(xyz[:4],project(matrix,xyz[:4],camera),camera)
    assert fit["candidate_count"] >= 2
    assert fit["ambiguous"]
    assert not fit["valid"]


def test_temporal_gaps_and_jump_rejection(scene):
    camera,matrix,xyz = scene
    fit = solve(xyz[:4],project(matrix,xyz[:4],camera),camera)
    results = [copy.deepcopy(fit) for _ in range(5)]
    results[1].update(valid=False,reason="insufficient_points",matrix=None)
    results[2]["matrix"][:3,3] += [1,0,0]
    # No velocity is inferred across frame 1's missing observation.
    results[3]["matrix"][:3,3] += [1,0,0]
    screen_motion(results,np.arange(5)/30,np.zeros(3),Gates())
    assert results[2]["valid"] and results[3]["valid"]
    assert results[4]["reason"] == "temporal_jump"


def test_smoothing_never_fills_gap(scene):
    camera,matrix,xyz = scene
    uv = project(matrix,xyz[:4],camera)
    fit = solve(xyz[:4],uv,camera)
    results = [copy.deepcopy(fit) for _ in range(5)]
    results[2].update(valid=False,matrix=None)
    output = smooth(results,[xyz[:4]]*5,[uv]*5,camera,Gates())
    assert output[2] is None
    np.testing.assert_allclose(output[0],matrix,atol=1e-5)


@pytest.mark.parametrize("bad", ["focal","distortion","last_row"])
def test_invalid_camera(scene,bad):
    camera,_,_ = scene
    matrix,distortion = copy.deepcopy(camera)
    if bad == "focal":
        matrix[0,0] = -1
    elif bad == "distortion":
        distortion[0] = np.nan
    else:
        matrix[2,2] = 0
    with pytest.raises(ValueError):
        validate_camera(matrix,distortion)


@pytest.fixture
def dataset(tmp_path,scene):
    camera,matrix,box = scene
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),30,(1280,720))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.zeros((720,1280,3),np.uint8))
    writer.release()
    fingerprint = sha256(video)
    xyz = box[[0,1,2,3,7,6]]
    pixels = project(matrix,xyz,camera)
    points = [{"id":str(i),"object":"carton","xyz_m":x.tolist(),"seed_frame":0,
               "seed_uv_px":uv.tolist()} for i,(x,uv) in enumerate(zip(xyz,pixels))]
    annotation = {"schema_version":1,"video":"clip.mp4","video_sha256":fingerprint,
                  "image_size":[1280,720],"roi_xyxy":[0,0,1280,720],
                  "carton_dimensions_m":[.128,.089,.04],"coordinate_convention":"synthetic",
                  "points":points,"corrections":[],"invalid_intervals":[],"events":[],
                  "checks":[{"frame":10,"point":"0","uv_px":pixels[0].tolist()}]}
    annotation_path = tmp_path / "annotations.json"
    save_json(annotation_path,annotation)
    tracks = {"schema_version":1,"coordinate_space":"original_image_pixels","video_sha256":fingerprint,
              "annotation_sha256":sha256(annotation_path),"points":points,"frames":[
                  {"frame":i,"timestamp_seconds":i/30,"points":[
                      {"id":str(j),"valid":i != 5,"uv_px":uv.tolist() if i != 5 else None}
                      for j,uv in enumerate(pixels)]} for i in range(12)]}
    calibration = {"camera_matrix":camera[0].tolist(),"distortion_coefficients":camera[1].tolist(),
                   "image_size":[1280,720],"carton_dimensions_m":[.128,.089,.04],
                   "provenance":{"pilot_sha256":fingerprint},"ready_for_metric_reconstruction":False,
                   "sensitivity":{"parameters_fx_fy_cx_cy":[[1105,1125,640,360]],
                                  "distortion_coefficients":[[0,0,0,0,0]]}}
    ref_xyz = np.array([[0,0,.052],[.207,0,.052],[.207,.205,.052],[0,.205,.052]])
    reference = {"frame":0,"source_seconds":0.,"video_sha256":fingerprint,"image_size":[1280,720],
                 "inside_dimensions_m":[.207,.205,.052],"axis_convention":"synthetic",
                 "points":[{"xyz_m":x.tolist(),"uv_px":uv.tolist()} for x,uv in zip(ref_xyz,project(matrix,ref_xyz,camera))]}
    paths = [tmp_path/name for name in ["tracks.json","camera.json","annotations.json","reference.json"]]
    for path,doc in zip(paths,[tracks,calibration,annotation,reference]):
        save_json(path,doc)
    return paths


def test_complete_pipeline_preserves_invalid_frames(dataset,tmp_path):
    output = tmp_path / "result"
    summary = run(*dataset,output,render=True)
    assert summary["frames"] == 12
    assert summary["diagnostic_valid_frames"] == 11
    assert summary["segments"] == 2
    assert summary["visualization"]["decoded_frames"] == 12
    assert summary["reserved_projection_rms_px"] < .001
    assert not summary["ready_for_robot_execution"]
    trajectory = json.loads((output / "trajectory.json").read_text())
    assert trajectory["frames"][5]["T_camera_carton"] is None
    assert trajectory["frames"][5]["T_camera_carton_smoothed"] is None
    with pytest.raises(FileExistsError):
        run(*dataset,output)


def test_input_fingerprint_rejection(dataset,tmp_path):
    doc = json.loads(dataset[0].read_text())
    doc["video_sha256"] = "wrong"
    save_json(dataset[0],doc)
    with pytest.raises(ValueError,match="same original pilot"):
        run(*dataset,tmp_path / "result",render=False)
