"""Relocated calibration data retain their numbers and resolvable provenance."""

import hashlib
import json

from controller.demonstration.calibration.extract import sha256
from environment.config import ROOT


def numeric_fingerprint(document):
    """Hash each non-string scalar and its location, independently of file paths."""
    entries = []

    def visit(value, path):
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], path + [key])
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [index])
        elif not isinstance(value, str):
            entries.append([path, value])

    visit(document, [])
    encoded = json.dumps(entries, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def test_relocation_preserves_calibration_and_annotation_numbers():
    record = json.loads((ROOT / "data/demonstration/calibration/relocation.json").read_text())
    for entry in record["files"]:
        path = ROOT / entry["path"]
        assert sha256(path) == entry["sha256"], path
        assert numeric_fingerprint(json.loads(path.read_text())) == entry["numeric_sha256"], path


def test_relocated_images_and_provenance_are_consistent():
    image_hashes = {}
    for path in (ROOT / "data/stage2").glob("*.json"):
        document = json.loads(path.read_text())
        images = document.get("views", []) + document.get("confirmation_views", []) + document.get("images", [])
        for entry in images:
            image = (path.parent / entry["image"]).resolve()
            assert image.is_file(), image
            if image not in image_hashes:
                image_hashes[image] = sha256(image)
            if "sha256" in entry:
                assert image_hashes[image] == entry["sha256"]
        for source in document.get("frozen_inputs", {}).values():
            assert sha256(ROOT / source["path"]) == source["sha256"]
        for key, hash_key in (("annotations", "annotation_sha256"), ("benchmark", "benchmark_sha256")):
            if key in document and hash_key in document:
                assert sha256(ROOT / document[key]) == document[hash_key]

    calibration = ROOT / "data/demonstration/calibration"
    cameras = [calibration / "camera.json", *sorted((calibration / "comparison").glob("*.json"))]
    assert len(cameras) == 5
    for path in cameras:
        provenance = json.loads(path.read_text())["provenance"]
        annotations = ROOT / provenance["annotations"]
        assert sha256(annotations) == provenance["annotation_sha256"]
        views = json.loads(annotations.read_text())["views"]
        by_name = {view["id"]: (annotations.parent / view["image"]).resolve() for view in views}
        for name, expected in provenance["image_sha256"].items():
            assert image_hashes[by_name[name]] == expected
