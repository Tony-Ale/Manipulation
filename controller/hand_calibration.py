"""Check or generate the G1 hand calibration without training a policy."""

import argparse
from pathlib import Path

import numpy as np

from controller.acquisition import servo_parameters
from environment.cases import prepare_sampling, sample_case_geometry
from environment.config import ROOT, load_yaml, require_keys
from environment.model import HAND_NAMES
from environment.scene import Scene
from rl.config import load_config
from rl.force_learning import baseline_pickups
from rl.placement_env import PlacementEnv
from rl.seated_env import SeatedFeedbackEnv


HAND_CALIBRATION = ROOT / "assets/hand_calibration.yaml"

# Fixed unit used to measure the gains. Tuning policy.mean_scale must not
# cause a new calibration to cancel the researcher's change.
FINGER_CALIBRATION_SCALE = 0.020213840529322624


def _effort_gain(spans, friction):
    """Set the RMS change in motor torque to one joint-friction torque.

    Positive and negative unit actions have different available torque at
    the same posture. Give both directions equal weight at each decision.
    """
    sensitivity = np.sqrt(np.mean(np.square(np.asarray(spans, dtype=float)), axis=(0, 1)))
    if not np.isfinite(sensitivity).all() or np.any(sensitivity <= 0):
        raise ValueError("Cannot calibrate a finger with no usable effort range")
    return (np.asarray(friction) / (FINGER_CALIBRATION_SCALE * sensitivity)).tolist()


def _measure(env, native):
    grip, release = [], []
    count = 2 * len(env.environment_config["objects"]["types"])
    with SeatedFeedbackEnv(env.environment_config, env.controller_config, env.rl_config, learned_force=False) as baseline:
        action = np.zeros(baseline.action_space.shape, dtype=np.float32)
        for episode, _ in baseline_pickups(baseline, count, stream=2):
            for sample in episode["samples"]:
                grip.append((sample["negative"], sample["positive"]))
            # Only calibration continues past the grip collector's stopping point.
            end = baseline.controller.plan.demonstration.events["release"]["end_seconds"]
            while baseline.command_time < end:
                if baseline._done:
                    raise RuntimeError(f"Baseline ended during release on seed {episode['seed']}")
                command = baseline.nominal_command
                release.append(baseline.residual.effort_label(command, command)[1:])
                baseline.step(action)
    return dict(native_fingers=native,
                grip_gain=_effort_gain(grip, native["friction"]),
                release_gain=_effort_gain(release, native["friction"]))


def _validate(data, native):
    require_keys(data, "native_fingers grip_gain release_gain")
    require_keys(data["native_fingers"], "lower upper gain friction")

    def joints(name, values):
        array = np.asarray(values)
        if array.shape != (len(HAND_NAMES),) or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"Invalid hand calibration setting {name}")
        return array

    for key, expected in native.items():
        values = joints(key, data["native_fingers"][key])
        if not np.allclose(values, expected, rtol=0., atol=1e-8):
            raise ValueError(f"Hand calibration {key} differs from the robot. Recalibrate this hand.")
    for key in ("grip_gain", "release_gain"):
        if np.any(joints(key, data[key]) <= 0):
            raise ValueError(f"Hand calibration {key} must be positive")


def _format(data):
    def gains(key):
        rows = []
        for name, value in zip(HAND_NAMES, data[key], strict=True):
            label = name.removeprefix("right_hand_").removesuffix("_joint")
            rows.append(f"  - {str(value):21} # {label.replace('_', ' ').capitalize()}")
        return "\n".join(rows)

    hand = data["native_fingers"]
    return f"""# Unitree G1 right hand. Three fingers have seven independently controlled joints.
# Joint 0 is nearest the palm. Higher numbers run towards the fingertip.

# Training checks these values against the simulated hand before fitting the grip.
native_fingers:
  # Joint order is Thumb 0, Thumb 1, Thumb 2, Index 0, Index 1, Middle 0, Middle 1.
  lower:    {hand['lower']}  # Minimum target angle (rad)
  upper:    {hand['upper']}  # Maximum target angle (rad)
  gain:     {hand['gain']}  # Motor stiffness (N·m/rad)
  friction: {hand['friction']}  # Joint friction torque (N·m)

# While holding the object, scale each joint's grip effort and exploration noise.
grip_gain:
{gains("grip_gain")}

# At release, these replace the grip gains for opening effort and exploration noise.
release_gain:
{gains("release_gain")}
"""


def load_hand_calibration(env, path):
    """Create a missing file once. Never replace an existing calibration."""
    case, geometry = sample_case_geometry(env.environment_config, env.rl_config["seed"])
    scene = Scene(env.environment_config, case, geometry=geometry)
    lower, upper, gain, *_ = servo_parameters(scene)
    native = dict(lower=lower.tolist(), upper=upper.tolist(), gain=gain.tolist(),
                  friction=scene.model.dof_frictionloss[scene.joint_v[7:]].tolist())
    if not path.exists():
        print("Calibrating hand | two baseline pickups per object type", flush=True)
        data = _measure(env, native)
        _validate(data, native)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            output.write(_format(data))
    data = load_yaml(path)
    _validate(data, native)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HAND_CALIBRATION, help="Check an existing file or create a new one")
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--environment", default="configs/environment.yaml")
    parser.add_argument("--controller", default="configs/controller.yaml")
    args = parser.parse_args()
    environment = prepare_sampling(load_yaml(args.environment))
    environment["viewer"]["mode"] = "off"
    path = ROOT / args.output
    with PlacementEnv(environment, load_yaml(args.controller), load_config(args.config), learned_force=False) as env:
        load_hand_calibration(env, path)
    print(f"Hand calibration verified | {path}")


if __name__ == "__main__":
    main()
