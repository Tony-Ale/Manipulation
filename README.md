# Learning to pick up, hold and place objects

In [one demonstration](Humaniod%20project/pilot_compressed.mp4), a person places a carton in a container. An ORION-inspired baseline adapts that motion to a fixed-base Unitree G1 in MuJoCo. Through Proximal Policy Optimisation (PPO), the robot learns to adjust its reach, grip and placement for different objects.

The [included PPO model](runs/production) placed **76 of 100 objects** in validation. You can replay it alongside the baseline, [train from scratch](#train-or-resume) or [rebuild the baseline](#how-to-reproduce-the-baseline).

[Research story and papers](FROM_ORION_TO_LEARNED_MANIPULATION.md) · [Comparison with ORION](ORION_IMPLEMENTATION_COMPARISON.md)

## Set up

These commands use PowerShell and 64-bit Python 3.12.1. Run them from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1+cpu"
python -m pip install -e ".[rl,test]"
```

Run `python -m pytest -q` to check the installation. For faster collision checks, optionally build the C helper with `python -m controller.build_native` (Clang and LLD on Windows).

## Replay a controller

Run `python -m environment.run` to watch the baseline. To change what plays, edit [configs/environment.yaml](configs/environment.yaml) and run the same command again.

| What to watch | Setting |
|---|---|
| Baseline | Leave `run.controller` at `baseline`. |
| Trained controller | Set `run.controller` to `baseline_ppo`. |
| Both on the same scene | Set `run.compare` to `true` to play the baseline first, then PPO. |

`run.checkpoint` already points to `runs/production`. To replay your own policy, use its run or checkpoint folder. Only load checkpoints you trust.

Set `run.seed` to `97003` to see the trained controller place a triangular prism. The [episode log](runs/production/evaluations/episodes.csv) lists every validation seed and outcome.

## Reproduce the result

The released run reused 128 recorded baseline pickups to train the grip reference, then trained PPO from scratch for 50,176 steps. Its [validation results](runs/production/evaluations/summary.csv) include two planning failures, both counted as misses.

| Bottle | Cup | Triangular prism | L-block | Total |
|---|---|---|---|---|
| 21/25 | 21/25 | 18/25 | 16/25 | **76/100** |

This command evaluates the included checkpoint on the same scenes.

```powershell
python -m rl.evaluate --split validation --policy runs/production --output test_results/production
```

Validation starts at seed `97001`. The separate test set starts at `96001`. Both use 100 scenes and skip seeds once an object type has 25 scenes. The sampler varies starting angles and object dimensions (up to ±20%). Each container opening allows at least 5 mm per side when the object is centred at the planned angle of descent.

Run `python -m rl.evaluate` for the test set. It evaluates only `test.policy` in [configs/rl.yaml](configs/rl.yaml), which defaults to `baseline`. Use a fresh output directory for each evaluation.

The [training manifest](runs/production/manifest.json) records the code and input hashes at the time of training. Some files have since been cleaned up. The score above belongs to the bundled checkpoint.

## How the controller works

The baseline adapts the demonstrated path to the object's starting pose and the container's position. [Grasp search](controller/grasp_search.py) looks for opposing surfaces that support the finger pads. It favours grips that balance the object around its centre of mass and checks up to four approaches, taking the first feasible one.

![The baseline supplies a plan and grip examples. One PPO actor learns corrections during execution.](docs/training-pipeline.svg)

Every 50 ms, one PPO actor processes 205 robot and task measurements through two layers of 128 units. It sends 16 values to the controller. The seven finger outputs change roles as the task progresses.

| Output | When | What PPO changes |
|---|---|---|
| Arm (7) | Throughout the motion | Arm and wrist joint positions relative to the plan. |
| Fingers (7) | Acquisition | Finger positions as the hand closes. |
| Same fingers | Grip | How much effort to add to or subtract from the frozen grip reference as the object shifts in the hand. |
| Same fingers | Release | How much effort the fingers use to open at the scheduled release. |
| Placement (2) | Carry and descent | The horizontal target along both axes, using predicted rim clearance at entry and release. |

The **grip reference** is a neural network trained to predict baseline finger effort. It reads 198 of the 205 measurements, excluding the previous seven finger corrections. PPO also sees how the object has moved in the hand since lift-off. The placement head gets 11 extra measurements. Inverse kinematics converts the adjusted target into arm motion while tracking the planned tilt.

All heads share one reward for progress through pickup, transport and placement. Lost contact, slips, rotation in the hand, collisions and overhang near the rim during descent reduce it. A critic estimates the expected return during training.

For the **success bonus**, the final scene must match the demonstrated outcome. Throughout the last second of the 22-second episode, the object must be released, inside the container and supported by its floor. The [placement checks](configs/environment.yaml) allow up to 10° of tilt, 0.01 m/s of motion and 0.05 rad/s of rotation.

## Train or resume

Choose a starting point in [configs/rl.yaml](configs/rl.yaml), then run `python -m rl.training`. Each run writes its settings, checkpoints and results under `runs/`.

| Starting point | Settings |
|---|---|
| From scratch (default) | Leave `resume` and `force_learning.reference` null. |
| Fresh PPO with the included grip | Set `force_learning.reference` to `runs/production/grip/reference.pt` and leave `resume` null. This skips collection and grip training. |
| Continue PPO | Set `resume` to a run or checkpoint folder, such as `runs/production`. Leave `force_learning.reference` null and raise `total_timesteps` to the new total, e.g. `100000`. |

From scratch, training runs three stages.

1. **Collect grip effort.** The baseline records 128 pickups, 32 per object type, in `grip/effort.pt`. The object must lift at least 10 mm and stay in the hand at each 50 ms check until release begins. Collection stops before placement is scored.
2. **Train the grip reference.** The trainer fits the network on 96 pickups and uses the other 32 to select the weights with the lowest torque error. It saves them in `grip/reference.pt` and freezes them.
3. **Train PPO.** The default target and validation interval are both 50,000 steps. PPO finishes each 1,024-step rollout, so the first validation takes place at step 50,176. Resuming restores the policy, optimiser and scene sequence, then applies the current PPO settings.

**Hand calibration.** Training checks [the supplied calibration](assets/hand_calibration.yaml) and generates it if missing. Run `python -m controller.hand_calibration` to check it independently. To measure new gains without replacing the file, run `python -m controller.hand_calibration --output outputs/hand_calibration.yaml` with an unused path. This uses the hand model and two baseline pickups per object type.

**Tuning.** `policy.mean_scale` controls the size of arm and finger corrections. The finger scale affects acquisition, grip and release. `policy.log_std_init` sets initial exploration and `ppo.sde_sample_freq` controls how often PPO redraws noise. Changing these settings leaves the measured gains unchanged.

## How to reproduce the baseline

The [saved reference](data/demonstration/reference.json) is ready for replay and training. To rebuild it **from a fresh clone, start at step 3**. The repository includes the reviewed labels, camera fit and tracks. Steps 1–2 require the original full-resolution `pilot.mp4`, `calibration.mp4` and `calibration_2.mp4` in `Humaniod project/`. The included silent video is compressed for viewing. Use fresh output paths throughout.

1. **Calibrate the camera.** Measure the carton and pair its 3D corners with image pixels, following the [reviewed labels](data/annotations/calibration.json). Set `action` to `fit` in [configs/calibration.yaml](configs/calibration.yaml) and run `python -m controller.demonstration.calibration`. It writes `outputs/calibration/camera.json`. The pilot fit failed a depth check and returned exit code 2 after saving. Its measurements remain provisional. [Calibration guide](controller/demonstration/calibration/README.md)

2. **Track the carton.** Mark carton corners and rim points, then [label](data/annotations/tracking.json) occlusions, corrections and task events such as grasp and release. Optical flow follows those points. Exporting the reviewed tracks produces `observations.json` and `events.json`. [Tracking guide](controller/demonstration/tracking/README.md)

   ```powershell
   python -m controller.demonstration.tracking.optical_flow --output outputs/tracks
   python -m controller.demonstration.tracking.export --run outputs/tracks --output outputs/tracking
   ```

3. **Recover the 3D path.** Combine the camera fit and tracked corners with the [rim labels and opening dimensions](data/annotations/container.json). This writes the carton poses relative to the container in `trajectory.json`. [Reconstruction guide](controller/demonstration/reconstruction/README.md)

   ```powershell
   python -m controller.demonstration.reconstruction.run --output outputs/reconstruction --no-render
   ```

   To use your own results from steps 1–2, add `--camera outputs/calibration/camera.json --observations outputs/tracking/observations.json`.

4. **Export the reference.** The [keyframe labels](data/annotations/keyframes.json) mark the grasp, lift, placement and release, including the visible thumb position at grasp. Combine them with the trajectory and events. Review `plan.json` before exporting. The exporter uses [324 recovered poses](data/demonstration/reconstruction/REPORT.md) and interpolates the remaining 127 frames.

   ```powershell
   python -m controller.demonstration.graphs.run --reconstruction outputs/reconstruction --no-render --output outputs/graphs
   python -m controller.demonstration.export_reference --plan outputs/graphs/plan.json --output outputs/reference.json
   ```

   If you repeated step 2, add `--tracking outputs/tracking` to the first command.

5. **Replay the baseline.** Point both `demonstration` in [configs/controller.yaml](configs/controller.yaml) and `scene_variation.fit_demonstration` in the environment config to `outputs/reference.json`. This keeps the planner and the container sampler on the same trajectory. Select `baseline` with comparison off and run `python -m environment.run`.

The Unitree G1 model comes from MuJoCo Menagerie revision `0059d4335f8156206f63a35662313385f7ad6d74`. Its [license](assets/menagerie/unitree_g1/LICENSE) is included.
