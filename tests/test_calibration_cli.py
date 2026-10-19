"""One calibration config dispatches the existing mathematical pipeline."""

import pytest

from environment.config import ROOT, load_yaml
import controller.demonstration.calibration.__main__ as cli


def test_fit_uses_selected_multiface_method_without_altering_settings(monkeypatch, tmp_path):
    config = load_yaml("configs/calibration.yaml")
    config["output"] = str(tmp_path / "fit")
    captured = {}
    def fit(annotations, pilot, output, **settings):
        captured.update(annotations=annotations, pilot=pilot, output=output, **settings)
        return {"ready_for_metric_reconstruction": False}
    monkeypatch.setattr(cli, "run", fit)
    assert not cli.calibrate(config)["ready_for_metric_reconstruction"]
    assert captured["annotations"] == ROOT / config["annotations"]
    assert captured["model"] == "pinhole" and captured["aspect"] == "free"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("action,function", [("extract", "extract"), ("crop", "crop"),
                                             ("refine", "refine_file"), ("diagnose", "diagnose")])
def test_preparation_and_review_dispatch_reuse_existing_functions(monkeypatch, action, function):
    config = load_yaml("configs/calibration.yaml")
    config["action"] = action
    config["crop"]["image"] = "frame.png"
    calls = []
    monkeypatch.setattr(cli, function, lambda *args: calls.append(args))
    cli.calibrate(config)
    assert len(calls) == 1
    if action == "extract":
        assert calls[0][2] == list(range(7, 82, 2))


@pytest.mark.parametrize("value", [0, -1, float("nan"), True])
def test_invalid_extraction_interval_is_rejected(value):
    config = load_yaml("configs/calibration.yaml")
    config["action"] = "extract"
    config["extract"]["interval"] = value
    with pytest.raises(ValueError):
        cli.calibrate(config)


def test_only_one_calibration_entry_point():
    directory = ROOT / "controller/demonstration/calibration"
    commands = [path.name for path in directory.glob("*.py")
                if 'if __name__ == "__main__"' in path.read_text(encoding="utf-8")]
    assert commands == ["__main__.py"]
