"""Starting layouts, the robot's usable opening and the minimum feature size."""

import numpy as np
import pytest
import yaml

from environment.cases import invalid_layout, prepare_sampling, sample_case, validate_sampling_domain
from environment.config import ROOT, load_yaml
from environment.objects import DIMENSIONS, variation_bounds


@pytest.mark.parametrize(("section", "key", "value"), [
    (None, "variation", {"object_mass": [0.23, 0.23]}),
    ("scene", "object_mass", 0.23),
    ("scene", "sliding_friction", 0.73),
])
def test_environment_yaml_rejects_internal_sampling_overrides(tmp_path, section, key, value):
    config = yaml.safe_load((ROOT / "configs/environment.yaml").read_text())
    fields = config if section is None else config[section]
    fields[key] = value
    path = tmp_path / "environment.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="internal"):
        load_yaml(path)


def test_sampled_sizes_and_layouts():
    requested = load_yaml("configs/environment.yaml")
    requested["objects"]["types"] = list(DIMENSIONS)
    requested["objects"]["variation_percent"] = 5
    config = prepare_sampling(requested)
    active_types = tuple(config["objects"]["types"])
    scene = config["scene"]
    maximum_opening = np.array(scene["container_size"][:2])
    reserve = config["scene_variation"]["minimum_opening_clearance"]
    angles, openings = [], []
    for kind in active_types:
        config["objects"]["types"] = [kind]
        entry = config["objects"][kind]
        nominal = entry["dimensions"]
        low, high = variation_bounds(entry)
        assert -5 <= low <= 0 and high == 5
        for seed in range(12):
            case = sample_case(config, seed)
            assert case == sample_case(config, seed)
            yaw = case["object_yaw_deg"]
            opening = np.array(case["container_size"][:2])
            assert 0 <= yaw < 360
            assert np.all(opening <= maximum_opening)
            assert case["container_size"][2] == scene["container_size"][2]
            assert np.all(np.sort(opening) + 1e-12 >= np.sort(case["object_size"][:2]) + 2 * reserve)
            angles.append(yaw)
            openings.append(opening)
            for name, size in case["object_dimensions"].items():
                assert nominal[name] * (1 + low / 100) <= size <= nominal[name] * (1 + high / 100)
            realized = {**scene, "object_yaw_deg": yaw, "container_size": case["container_size"]}
            assert invalid_layout(realized, case, config["sampling"]["minimum_clearance"]) is None
    assert max(angles) - min(angles) > 270
    assert np.all(np.ptp(openings, axis=0) > 0.01)


def test_fit_can_require_turning_without_changing_initial_yaw():
    config = load_yaml("configs/environment.yaml")
    config["scene_variation"].pop("fit_demonstration")
    config["objects"].update(types=["carton"], variation_percent=0)
    config["scene_variation"]["object_yaw_deg"] = [0, 0]
    config["scene"]["container_size"] = [0.100, 0.140, 0.052]
    case = sample_case(config, 7)
    assert case["object_yaw_deg"] == 0
    opening = np.array(case["container_size"][:2])
    footprint = np.array(case["object_size"][:2])
    minimum = 2 * config["scene_variation"]["minimum_opening_clearance"]
    assert footprint[0] > opening[0]
    assert np.all(footprint[::-1] + minimum <= opening + 1e-12)
    config["scene"]["container_size"][0] = 0.095
    with pytest.raises(ValueError):
        validate_sampling_domain(config)


@pytest.mark.parametrize("fit_demo", [False, True])
def test_sampled_opening_can_fit_every_upright_angle(fit_demo):
    config = load_yaml("configs/environment.yaml")
    config["objects"].update(types=["carton"], variation_percent=0)
    variation = config["scene_variation"]
    if not fit_demo:
        variation.pop("fit_demonstration")
    variation["fit_all_yaws"] = True
    validate_sampling_domain(config)

    openings = []
    for seed in (7, 14, 42):
        case = sample_case(config, seed)
        assert case == sample_case(config, seed)
        lower = np.linalg.norm(case["object_size"][:2]) + 2 * variation["minimum_opening_clearance"]
        opening = np.asarray(case["container_size"][:2])
        assert np.all(opening + 1e-12 >= lower)
        assert np.all(opening <= config["scene"]["container_size"][:2])
        assert invalid_layout(config["scene"], case, config["sampling"]["minimum_clearance"]) is None
        openings.append(opening)
    assert np.all(np.ptp(openings, axis=0) > 0)

    config["scene"]["container_size"][0] = 0.150
    with pytest.raises(ValueError, match="maximum size exceeds"):
        validate_sampling_domain(config)


def test_grasp_clearance_subtracts_total_gap_once():
    requested = load_yaml("configs/environment.yaml")
    requested["objects"]["types"] = ["mug"]
    requested["objects"]["variation_percent"] = {"min": -20, "max": 100}
    reserve = requested["sampling"]["grasp_clearance"]
    prepared_config = prepare_sampling(requested)
    requested["sampling"]["grasp_clearance"] = 0.
    no_reserve = prepare_sampling(requested)
    mug = prepared_config["objects"]["mug"]
    radius = mug["dimensions"]["radius"]
    difference = no_reserve["objects"]["mug"]["variation_percent"]["max"] - variation_bounds(mug)[1]
    assert difference == pytest.approx(100 * reserve / (2 * radius))
    repeated = prepare_sampling(prepared_config)
    assert repeated == prepared_config


def test_small_features_keep_their_nominal_size_as_the_lower_bound():
    config = load_yaml("configs/environment.yaml")
    config["objects"]["types"] = ["l_block"]
    config["objects"]["variation_percent"] = 50
    config = prepare_sampling(config)
    block = config["objects"]["l_block"]
    floor = config["sampling"]["minimum_dimension"]
    thickness = block["dimensions"]["thickness"]
    assert thickness < floor < block["dimensions"]["height"]
    low, _ = variation_bounds(config["objects"]["l_block"])
    assert block["dimensions"]["height"] * (1 + low / 100) == pytest.approx(floor)
    for seed in range(20):
        dims = sample_case(config, seed)["object_dimensions"]
        assert dims["thickness"] >= thickness
        assert min(dims["length"], dims["width"], dims["height"]) >= floor
