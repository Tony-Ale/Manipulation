"""One configured entry point for calibration preparation, fitting and review."""

import argparse
import math

import numpy as np

from environment.config import ROOT, load_yaml, require_keys
from .diagnostics import diagnose
from .extract import extract
from .refine_edges import refine_file
from .review_crops import crop
from .run_multiface import run


def calibrate(config):
    """Dispatch a reviewed stage; never guess annotations or silently promote a camera."""
    require_keys(config, "action video pilot annotations output extract crop fit diagnose")
    action = config["action"]
    if action not in ("extract", "crop", "refine", "fit", "diagnose"):
        raise ValueError("Unknown calibration action")
    output = ROOT / config["output"]
    annotations = ROOT / config["annotations"]
    if action == "extract":
        settings = config["extract"]
        require_keys(settings, "start stop interval")
        values = [settings[name] for name in ("start", "stop", "interval")]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise ValueError("Extraction times must be finite numbers")
        start, stop, interval = values
        if start < 0 or stop <= start or interval <= 0:
            raise ValueError("Require 0 <= start < stop and interval > 0")
        return extract(ROOT / config["video"], output, np.arange(start, stop, interval).tolist())
    if action == "crop":
        settings = config["crop"]
        require_keys(settings, "image box")
        if not isinstance(settings["image"], str) or not settings["image"].strip():
            raise ValueError("crop.image must name a frame")
        if (not isinstance(settings["box"], list) or len(settings["box"]) != 4
                or any(type(value) is not int for value in settings["box"])):
            raise ValueError("crop.box must contain four integers")
        return crop(ROOT / settings["image"], output / "crop.png", settings["box"])
    if action == "refine":
        return refine_file(annotations, output / "refined_annotations.json")
    if action == "fit":
        settings = config["fit"]
        require_keys(settings, "model aspect")
        if settings["model"] not in ("pinhole", "radial1") or settings["aspect"] not in ("free", "square"):
            raise ValueError("Expected model pinhole/radial1 and aspect free/square")
        return run(annotations, ROOT / config["pilot"], output, **settings)
    settings = config["diagnose"]
    require_keys(settings, "camera pilot_observations")
    return diagnose([annotations], ROOT / settings["camera"], ROOT / settings["pilot_observations"], output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/calibration.yaml")
    args = parser.parse_args()
    config = load_yaml(args.config)
    result = calibrate(config)
    if config["action"] == "fit" and not result["ready_for_metric_reconstruction"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
