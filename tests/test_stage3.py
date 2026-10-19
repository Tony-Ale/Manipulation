"""Stage 3 geometry, missing-data policy, tracking and export regression tests."""

import copy
import json

import cv2
import numpy as np
import pytest

from controller.demonstration.calibration.extract import sha256
from controller.demonstration.tracking.data import load_annotations, save_json, to_local, to_original
from controller.demonstration.tracking.export import check_errors, export, reviewed_tracks
from controller.demonstration.tracking.lk import flow_step, track
from controller.demonstration.tracking.review import extract


@pytest.fixture
def dataset(tmp_path):
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    assert writer.isOpened()
    rng = np.random.default_rng(8)
    patch = rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
    for index in range(16):
        frame = np.zeros((120, 160, 3), np.uint8)
        frame[40:70, 40+index:70+index] = patch
        writer.write(frame)
    writer.release()
    doc = {"schema_version": 1, "video": "clip.mp4", "video_sha256": sha256(video),
           "image_size": [160,120], "roi_xyxy": [0,0,160,120],
           "carton_dimensions_m": [.128,.089,.04],
           "points": [{"id":"A", "object":"carton", "xyz_m":[0,0,0],
                       "seed_frame":0, "seed_uv_px":[55,55]}],
           "corrections": [], "invalid_intervals": [],
           "checks": [{"frame":10, "point":"A", "uv_px":[65,55]}],
           "events": [{"name":"transport", "start_frame":1, "end_frame":14,
                       "evidence":"synthetic translation"}]}
    path = tmp_path / "annotations.json"
    save_json(path, doc)
    return path, doc


def test_coordinate_roundtrip():
    points = np.array([[1800.,850.], [2345.2,1457.9], [3349.,2159.]])
    roi, size = [1800,850,3350,2160], (640,541)
    np.testing.assert_allclose(to_original(to_local(points,roi,size),roi,size),points)
    np.testing.assert_allclose(to_local(points[0],roi,size), .5*np.array(size)/[1550,1310]-.5)


@pytest.mark.parametrize("mutation", ["duplicate", "leakage", "outside", "fractional_roi", "conflict", "unordered"])
def test_bad_annotations_rejected(dataset, mutation):
    path, doc = dataset
    if mutation == "duplicate":
        doc["points"].append(copy.deepcopy(doc["points"][0]))
    elif mutation == "leakage":
        doc["corrections"] = copy.deepcopy(doc["checks"])
    elif mutation == "outside":
        doc["points"][0]["seed_uv_px"] = [180,55]
    elif mutation == "fractional_roi":
        doc["roi_xyxy"][0] = .5
    elif mutation == "conflict":
        doc["corrections"] = [{"frame":5,"point":"A","uv_px":[60,55]}]
        doc["invalid_intervals"] = [{"point":"A","start_frame":4,"end_frame":6,"reason":"hidden"}]
    else:
        doc["events"].append({"name":"bad","start_frame":0,"end_frame":2,"evidence":"bad order"})
    save_json(path,doc)
    with pytest.raises(ValueError):
        load_annotations(path)


def test_video_fingerprint(dataset):
    path, doc = dataset
    doc["video_sha256"] = "changed"
    save_json(path,doc)
    with pytest.raises(ValueError, match="Video changed"):
        load_annotations(path)


def test_lk_translation_and_texture_loss():
    rng = np.random.default_rng(3)
    first = rng.integers(0,255,(120,160),dtype=np.uint8)
    second = cv2.warpAffine(first,np.float32([[1,0,2],[0,1,1]]),(160,120))
    xy, valid, _, _ = flow_step(first,second,np.array([[70,60]],np.float32))
    assert valid[0]
    np.testing.assert_allclose(xy[0],[72,61],atol=.15)
    _, valid, _, _ = flow_step(np.zeros_like(first),np.zeros_like(first),np.array([[70,60]],np.float32))
    assert not valid[0]


def test_review_missing_policy_and_checks(dataset):
    _, doc = dataset
    snapshot = copy.deepcopy(doc)
    doc["invalid_intervals"] = [{"point":"A","start_frame":5,"end_frame":11,"reason":"hidden"}]
    raw = {"uv_px":np.tile([55,55],(16,1,1)),"visible":np.ones((16,1),bool),
           "timestamp_seconds":np.arange(16)/30}
    xy,valid,reasons,times,events = reviewed_tracks(doc,raw,snapshot)
    assert not valid[5:12].any()
    assert reasons[7,0] == "hidden"
    assert events[0]["start_seconds"] == times[1]
    checks = check_errors(doc,xy,valid)
    assert checks["usable"] == 0 and checks["rms_px"] is None
    snapshot["points"][0]["seed_uv_px"][0] += 1
    with pytest.raises(ValueError,match="Inference input changed"):
        reviewed_tracks(doc,raw,snapshot)


def test_short_or_malformed_tracks_rejected(dataset):
    _,doc = dataset
    raw = {"uv_px":np.zeros((5,1,2)), "visible":np.ones((5,1),bool),
           "timestamp_seconds":np.arange(5)/30}
    with pytest.raises(ValueError,match="missing frame"):
        reviewed_tracks(doc,raw,doc)
    raw["timestamp_seconds"][:] = 0
    with pytest.raises(ValueError,match="timestamps"):
        reviewed_tracks(doc,raw,doc)


def test_label_timestamp_mismatch_rejected(dataset):
    _, doc = dataset
    doc["checks"][0]["source_seconds"] = 12.0
    raw = {"uv_px":np.zeros((16,1,2)), "visible":np.ones((16,1),bool),
           "timestamp_seconds":np.arange(16)/30}
    with pytest.raises(ValueError, match="timestamp"):
        reviewed_tracks(doc,raw,doc)


def test_review_counts_variable_rate_frames_without_seeking(tmp_path, monkeypatch):
    class VariableRateCapture:
        index = -1
        timestamps = [0., .03, .09, .16]

        def isOpened(self):
            return True

        def read(self):
            self.index += 1
            return (True, np.zeros((40,60,3),np.uint8)) if self.index < 4 else (False,None)

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 60
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 40
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.timestamps[self.index] * 1000
            raise AssertionError("Do not trust seek-derived frame IDs")

        def set(self, *_):
            raise AssertionError("Review extraction must not seek")

        def release(self):
            pass

    monkeypatch.setattr("controller.demonstration.tracking.review.cv2.VideoCapture",lambda *_: VariableRateCapture())
    video = tmp_path / "source.mp4"
    video.write_bytes(b"fingerprint fixture")
    output = tmp_path / "crops"
    extract(video,output,[0,.08,.14],[0,0,60,40])
    manifest = json.loads((output / "manifest.json").read_text())
    assert [item["frame"] for item in manifest["frames"]] == [0,2,3]
    assert [item["seconds"] for item in manifest["frames"]] == [0,.09,.16]


def test_lost_tracks_require_reseed(dataset,tmp_path):
    path,doc = dataset
    doc["invalid_intervals"] = [{"point":"A","start_frame":4,"end_frame":6,"reason":"hidden"}]
    doc["corrections"] = [{"frame":12,"point":"A","uv_px":[67,55]}]
    save_json(path,doc)
    output = tmp_path / "lk"
    track(path,output)
    with np.load(output / "raw_tracks.npz") as raw:
        assert not raw["visible"][4:12].any()
        assert raw["visible"][12,0]
        np.testing.assert_allclose(raw["uv_px"][12,0],[67,55],atol=.001)


@pytest.mark.parametrize("roi_width", [160,159])
def test_end_to_end_video_export(dataset,tmp_path,roi_width):
    path,doc = dataset
    doc["roi_xyxy"][2] = roi_width
    save_json(path,doc)
    run, output = tmp_path / "run", tmp_path / "review"
    track(path,run)
    summary = export(path,run,output)
    assert summary["frame_count"] == 16
    assert summary["review_video"]["encoded_frames"] == 16
    assert summary["review_video"]["encoded_size"][1] % 2 == 0
    assert summary["checks"]["usable"] == 1
    assert summary["checks"]["max_px"] < 1
    assert not summary["metric_reconstruction_accepted"]
    saved = json.loads((output / "observations.json").read_text())
    assert len(saved["frames"]) == 16
    assert (output / "REPORT.md").exists()
    with pytest.raises(FileExistsError):
        export(path,run,output)
