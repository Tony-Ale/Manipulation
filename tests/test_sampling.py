"""Size-aware starting clearance and inexpensive experiment preflight checks."""

from copy import deepcopy

import numpy as np
import pytest

from environment.cases import footprint_clearance, invalid_layout, sample_case, validate_sampling_domain, prepare_sampling
from environment.objects import variation_bounds
from environment.config import load_yaml


@pytest.fixture(scope="module")
def prepared_config():
    value = load_yaml("configs/environment.yaml")
    value = prepare_sampling(value)
    return value


@pytest.fixture
def config(prepared_config):
    return deepcopy(prepared_config)


@pytest.mark.parametrize("kind", ["carton", "bottle", "cup", "mug", "ball"])
def test_maximum_sizes_are_sampleable_without_changing_ranges(config, kind):
    config["objects"]["types"] = [kind]
    entry = config["objects"][kind]
    entry["dimensions"] = {key: value * (1 + variation_bounds(entry)[1] / 100)
                           for key, value in entry["dimensions"].items()}
    entry["variation_percent"] = 0
    validate_sampling_domain(config)
    for seed in range(8):
        case = sample_case(config, seed)
        assert case["object_dimensions"] == entry["dimensions"]
        assert footprint_clearance(config["scene"], case) >= config["sampling"]["minimum_clearance"]
        assert invalid_layout(config["scene"], case, config["sampling"]["minimum_clearance"]) is None
        for name in ("carton_xy", "container_xy"):
            offset = np.asarray(case[name]) - config["scene"][name]
            bounds = np.asarray(config["variation"][name])
            assert np.all(offset >= bounds[:, 0] - np.finfo(float).eps)
            assert np.all(offset <= bounds[:, 1] + np.finfo(float).eps)


def test_clearance_uses_euclidean_corner_gap_and_inclusive_boundary():
    scene = {"carton_yaw_deg": 0., "container_size": [1., 1., 1.],
             "wall_thickness": 0., "table_xy": [0., 0.], "table_size": [10., 10., 1.]}
    case = {"carton_xy": [0., 0.], "container_xy": [1.3, 1.4],
            "object_bounds": [[-.5, -.5, -.5], [.5, .5, .5]]}
    assert footprint_clearance(scene, case) == pytest.approx(.5)
    assert invalid_layout(scene, case, .49) is None
    assert invalid_layout(scene, case, .51) == "object_container_clearance_below_minimum"
    case["container_xy"] = [1.25, 0.]
    assert invalid_layout(scene, case, .25) is None
    case["container_xy"] = [1., 0.]
    assert invalid_layout(scene, case) == "carton_container_footprints_not_separated"


def test_handle_and_yaw_change_required_separation(config):
    from environment.objects import geometry_from_case
    config["objects"]["types"] = ["mug"]
    mug = geometry_from_case(config)
    case = {"carton_xy": config["scene"]["carton_xy"],
            "container_xy": config["scene"]["container_xy"], "object_bounds": mug.bounds}
    gap = footprint_clearance(config["scene"], case)
    config["scene"]["carton_yaw_deg"] += 180
    assert footprint_clearance(config["scene"], case) > gap


@pytest.mark.parametrize("bad", [-1., float("nan"), float("inf"), True, "0.01"])
def test_invalid_clearance_is_rejected_before_sampling(config, bad):
    config["sampling"]["minimum_clearance"] = bad
    with pytest.raises(ValueError, match="minimum_clearance"):
        sample_case(config, 42)
    with pytest.raises(ValueError, match="minimum_clearance"):
        validate_sampling_domain(config)


def test_preflight_does_not_change_config_or_random_streams(config):
    before = deepcopy(config)
    rng_before = np.random.get_state()
    first = sample_case(config, 96001)
    validate_sampling_domain(config)
    assert first == sample_case(config, 96001)
    assert config == before
    rng_after = np.random.get_state()
    np.testing.assert_array_equal(rng_before[1], rng_after[1])
    assert rng_before[2:] == rng_after[2:]


def test_preflight_rejects_maximum_size_even_if_nominal_size_fits(config):
    config["objects"]["types"] = ["ball"]
    config["objects"]["ball"]["dimensions"]["radius"] = .095
    config["objects"]["ball"]["variation_percent"] = 10
    with pytest.raises(ValueError, match="ball: maximum size exceeds the container opening"):
        validate_sampling_domain(config)


def test_preflight_reports_table_and_clearance_conflicts(config):
    config["objects"]["types"] = ["ball"]
    config["scene"]["table_size"][:2] = [.04, .04]
    with pytest.raises(ValueError, match="ball:.*table"):
        validate_sampling_domain(config)
    config = load_yaml("configs/environment.yaml")
    config["sampling"]["minimum_clearance"] = 1.
    with pytest.raises(ValueError, match="maximum size cannot satisfy minimum_clearance"):
        validate_sampling_domain(config)


def test_preflight_checks_position_ranges_not_just_table_space(config):
    config["objects"]["types"] = ["ball"]
    config["scene"]["carton_xy"] = config["scene"]["container_xy"].copy()
    for name in ("carton_xy", "container_xy"):
        config["variation"][name] = [[0., 0.], [0., 0.]]
    with pytest.raises(ValueError, match="position ranges"):
        validate_sampling_domain(config)


def test_training_preflight_stops_before_collecting_scenes_or_training(config, monkeypatch):
    import rl.training as training
    config["sampling"]["minimum_clearance"] = 1.
    monkeypatch.setattr("sys.argv", ["rl.training"])
    real_load = training.load_yaml
    monkeypatch.setattr(training, "load_yaml", lambda path:
                        deepcopy(config) if path == "configs/environment.yaml" else real_load(path))
    monkeypatch.setattr(training, "prepare_validation_cases", lambda *args:
                        pytest.fail("Must not collect scenes before preflight passes"))
    monkeypatch.setattr(training, "train", lambda *args, **kwargs:
                        pytest.fail("Must not launch training before preflight passes"))
    with pytest.raises(ValueError, match="minimum_clearance"):
        training.main()


def test_asymmetric_dimensions_and_size_aware_layouts(config):
    for kind in config["objects"]["types"]:
        config["objects"]["types"] = [kind]
        entry = config["objects"][kind]
        low, high = variation_bounds(entry)
        nominal = np.array(list(entry["dimensions"].values()))
        for seed in range(100):
            case = sample_case(config, seed)
            actual = np.array(list(case["object_dimensions"].values()))
            assert np.all(actual >= nominal * (1 + low / 100))
            assert np.all(actual <= nominal * (1 + high / 100))
            assert invalid_layout(config["scene"], case, .02) is None
            assert case == sample_case(config, seed)


def test_startup_caps_requested_range_once(config, capsys):
    config["objects"]["mug"]["dimensions"]["radius"] = .0525
    config["objects"]["mug"]["variation_percent"] = {"min": -10, "max": 70}
    config = prepare_sampling(config)
    value = config["objects"]["mug"]["variation_percent"]
    assert value["min"] == -10
    assert 17 < value["max"] < 18
    assert "requested maximum 70%" in capsys.readouterr().out


@pytest.mark.parametrize("bounds", [{"min": -100, "max": 30}, {"min": 30, "max": -10},
                                     {"min": -10, "max": float('nan')}])
def test_invalid_asymmetric_size_bounds(config, bounds):
    config["objects"]["carton"]["variation_percent"] = bounds
    with pytest.raises(ValueError, match="variation_percent"):
        sample_case(config, 42)


def test_grasp_clearance_subtracts_total_gap_once(capsys):
    requested = load_yaml("configs/environment.yaml")
    requested["objects"]["mug"]["variation_percent"]["max"] = 100
    prepared_config = prepare_sampling(requested)
    before = deepcopy(requested)
    requested["sampling"]["grasp_clearance"] = 0.
    no_reserve = prepare_sampling(requested)
    mug = prepared_config["objects"]["mug"]
    radius = mug["dimensions"]["radius"]
    difference = no_reserve["objects"]["mug"]["variation_percent"]["max"] - variation_bounds(mug)[1]
    assert difference == pytest.approx(100 * .005 / (2 * radius))
    assert requested["objects"] == before["objects"]
    repeated = prepare_sampling(prepared_config)
    assert repeated == prepared_config
    assert "grasp clearance 5 mm" in capsys.readouterr().out


@pytest.mark.parametrize("reserve", [-.001, True, None, float('nan'), float('inf')])
def test_invalid_grasp_clearance_rejected_before_model_build(config, reserve, monkeypatch):
    config["sampling"]["grasp_clearance"] = reserve
    monkeypatch.setattr("environment.scene.Scene", lambda *args: pytest.fail("Invalid clearance must fail first"))
    with pytest.raises(ValueError, match="sampling.grasp_clearance"):
        prepare_sampling(config)


def test_grasp_clearance_cannot_consume_whole_opening(config):
    config["sampling"]["grasp_clearance"] = 1.
    with pytest.raises(ValueError, match="smaller than the hand opening"):
        prepare_sampling(config)


def test_minimum_size_must_fit_after_grasp_clearance(config):
    config["objects"]["mug"]["dimensions"]["radius"] = .0525
    config["objects"]["mug"]["variation_percent"] = {"min": 20, "max": 30}
    with pytest.raises(ValueError, match="mug: minimum size exceeds usable hand opening"):
        prepare_sampling(config)
