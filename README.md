# Learning to pick and place with a Unitree G1

This project teaches a simulated Unitree G1 to pick up and place objects in MuJoCo. An [ORION](https://arxiv.org/abs/2405.20321)-inspired planner adapts the motion from [one video of a person placing a carton](Humaniod%20project/pilot_compressed.mp4). A policy trained with Proximal Policy Optimisation (PPO) corrects the robot’s reach, grip and placement as it moves.

The [PPO controller](runs/production) placed **86/100** objects, double the analytical baseline’s **43/100**. Validation covered four object types, varied starting poses and different container openings.

![The Unitree G1 picks up a bottle, cup, triangular prism and L-block and places each in a container.](docs/pick-and-place.gif)

[Watch at normal speed (1080p MP4, 22 seconds)](docs/pick-and-place.mp4) · The preview plays at 2× speed.

[Research story and papers](FROM_ORION_TO_LEARNED_MANIPULATION.md) · [ORION comparison](ORION_IMPLEMENTATION_COMPARISON.md) · [Controller diagram](#how-the-controller-works) · [Train or resume](#train-or-resume)

## Set up

The robot model, [demonstration reference](data/demonstration/reference.json) and trained policy are included. Run these commands from the repository root in PowerShell. The tested setup uses 64-bit Python 3.12.1 on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1+cpu"
python -m pip install -e ".[rl,test]"
```

Run `python -m pytest -q` to check the installation. To speed up collision checks on Windows, install Clang and LLD and run `python -m controller.build_native`.

## Replay a controller

```powershell
python -m environment.run
```

The viewer opens with the baseline. Edit [configs/environment.yaml](configs/environment.yaml) and rerun the command to change the replay.

| Replay | `run.controller` | `run.compare` |
|---|---|---|
| Baseline only | `baseline` | `false` |
| Trained policy only | `baseline_ppo` | `false` |
| Baseline, then PPO on the same scene | `baseline` | `true` |

To reproduce the demo, select `baseline_ppo` and set `run.seed` to `97021` (bottle), `97023` (cup), `97003` (triangular prism) or `97008` (L-block).

`run.checkpoint` points to `runs/production`, which loads the [300,032-step checkpoint](runs/production/checkpoints/step_000300032). To replay another policy, supply a trusted run or checkpoint folder. See the [viewer guide](environment/visualization/README.md) for playback controls and recording.

## Validation results

The analytical baseline achieved **43/100**. PPO reached **78/100** at 50,176 steps and peaked at **86/100** at 300,032 steps.

We trained for 500,736 steps with the same [frozen grip reference](runs/production/grip/reference.pt) and evaluated PPO every 50,000 steps on the same 100 scenes. The [validation log](runs/production/evaluations/episodes.csv) counts both planning failures as misses.

| Bottle | Cup | Triangular prism | L-block | [Total](runs/production/evaluations/summary.csv) |
|---:|---:|---:|---:|---:|
| 19/25 | 25/25 | 21/25 | 21/25 | **86/100** |

For the final second of a 22-second episode, the hand must leave the object resting inside the container, supported by its floor. The [success checks](configs/environment.yaml) require matching final contacts and limit tilt to 10°, linear speed to 0.01 m/s and angular speed to 0.05 rad/s.

Each command evaluates one controller on the same 100 scenes. Use a new output folder each time.

```powershell
python -m rl.evaluate --split validation --policy runs/production --output test_results/production
python -m rl.evaluate --split validation --policy baseline --output test_results/validation_baseline
```

Validation starts at seed `97001`. Both splits use 25 scenes per object type. Dimensions vary by up to ±20% within the size limits. Each opening allows at least 5 mm per side when the object is centred at its planned descent angle.

`python -m rl.evaluate` alone runs the separate **test set** from seed `96001`. It uses `test.policy` in [configs/rl.yaml](configs/rl.yaml), which defaults to the baseline.

## How the controller works

The baseline adapts the demonstrated path to the scene. [Grasp search](controller/grasp_search.py) finds opposing surfaces with room for the finger pads. The ranker favours a pinch close to the object’s centre of mass. The planner checks up to four approaches and takes the first feasible one.

![The baseline supplies grip examples and a motion plan. One PPO actor adjusts the plan through five control heads.](docs/training-pipeline.svg)

Every 50 ms, one neural network, the **actor**, processes 205 robot and task measurements. Its five heads share **16 outputs**. Seven control the arm, two shift the placement target and seven switch between finger position, grip effort and release effort.

| Head | When it acts | What it adjusts |
|---|---|---|
| Arm | Throughout the motion | Seven arm and wrist joint positions relative to the plan |
| Acquisition | As the hand closes | Finger positions to bring the pads into contact |
| Grip | When all three pads touch or the closing interval ends | Finger effort relative to the frozen grip reference |
| Placement | From lift-off to release | The horizontal target along both axes |
| Release | At the scheduled release | The effort used to open the fingers |

**Grip.** The frozen reference predicts seven joint efforts from 198 measurements, excluding the previous finger commands. The [grip correction network](rl/seated_policy.py) combines those efforts with 128 actor features and six measurements of how the object has shifted and rotated in the hand. It maps the 141 inputs through 64 hidden units to seven corrections. These start at zero and add to or subtract from the reference.

**Placement.** The policy uses 11 extra measurements. It sees the four current rim gaps, four predicted limits based on entry and release, the height of the object’s base above the rim and two horizontal offsets. [Inverse kinematics](controller/planned_tilt.py) converts the corrected target into arm movements while tracking the planned tilt.

**Learning.** All heads share one reward for progress through pickup, transport and placement. Lost contact, slipping, excessive rotation in the hand, collisions and overhang during descent reduce it. A critic estimates future reward during training.

## Train or resume

Choose a starting point in [configs/rl.yaml](configs/rl.yaml), then run `python -m rl.training`. Each run writes its settings, logs, checkpoints and evaluations under `runs/`.

| Starting point | `resume` | `force_learning.reference` |
|---|---|---|
| Train everything from scratch (default) | `null` | `null` |
| Train a fresh policy with the released grip reference | `null` | `runs/production/grip/reference.pt` |
| Continue an existing policy | Run or checkpoint folder, e.g. `runs/production` | `null` |

Training from scratch runs three steps automatically.

1. **Collect grip effort.** The baseline records 128 pickups, 32 per object type. Each object must rise at least 10 mm and remain in the hand at every 50 ms check until release.
2. **Fit the grip reference.** The network learns from 96 pickups. The trainer selects the weights with the lowest torque error on the other 32, saves them in `grip/reference.pt` and freezes them.
3. **Train PPO.** The default target and validation interval are 50,000 steps. PPO completes each 1,024-step rollout, so the first validation takes place at step 50,176.

Supplying a grip reference skips steps 1 and 2. To resume PPO, set `total_timesteps` to a total above the saved step. For example, use `resume: runs/production` and `total_timesteps: 500000` to continue from 300,032 steps. Training restores the policy, optimiser and scene sequence, then applies the current PPO settings.

Training checks the [hand calibration](assets/hand_calibration.yaml) and creates it if missing. Run `python -m controller.hand_calibration` to check it separately. To measure new gains, add `--output outputs/hand_calibration.yaml` with an unused path.

[Rollout metrics](runs/production/progress.csv) · [Training episodes](runs/production/grasp_episodes.csv) · [Run settings](runs/production/configuration.json) · [Training manifest](runs/production/manifest.json)

## How to reproduce the baseline

**Start at step 3 on a fresh clone.** The included [camera fit](data/demonstration/calibration/camera.json) and [carton tracks](data/demonstration/tracking/observations.json) let you rebuild the trajectory without the original videos. To repeat steps 1 and 2, place the original `pilot.mp4`, `calibration.mp4` and `calibration_2.mp4` in `Humaniod project/`. The compressed video is for viewing.

1. **[Calibrate the camera](controller/demonstration/calibration/README.md).** Pair measured carton corners with image pixels in the [calibration labels](data/annotations/calibration.json). With `action: fit` in [configs/calibration.yaml](configs/calibration.yaml), run `python -m controller.demonstration.calibration`. On the original recordings, the command saved `camera.json` before returning exit code 2 because two depth checks exceeded tolerance.

2. **[Track the carton](controller/demonstration/tracking/README.md).** Mark carton corners and rim points. Review the tracks and [label](data/annotations/tracking.json) occlusions, corrections and events such as grasp and release.

   ```powershell
   python -m controller.demonstration.tracking.optical_flow --output outputs/tracks
   python -m controller.demonstration.tracking.export --run outputs/tracks --output outputs/tracking
   ```

3. **[Recover the 3D path](controller/demonstration/reconstruction/README.md).** Combine the camera fit and tracked corners with the [container measurements](data/annotations/container.json). The reconstruction estimates a carton pose in 324 of 451 frames.

   ```powershell
   python -m controller.demonstration.reconstruction.run --output outputs/reconstruction --no-render
   ```

   To use fresh outputs from steps 1 and 2, add `--camera outputs/calibration/camera.json --observations outputs/tracking/observations.json`.

4. **[Build the task plan](controller/demonstration/graphs/README.md) and export the reference.** The builder matches the [event labels](data/annotations/tracking.json) to frame timestamps and combines them with the trajectory and [keyframes](data/annotations/keyframes.json). Review `plan.json` before exporting. The exporter interpolates the 127 missing poses and expresses the motion relative to the container.

   ```powershell
   python -m controller.demonstration.graphs.run --output outputs/graphs --no-render
   python -m controller.demonstration.export_reference --plan outputs/graphs/plan.json --output outputs/reference.json
   ```

   Use the same inputs as in step 3. For a fresh camera fit, add `--camera outputs/calibration/camera.json` to the first command. For fresh tracks, add `--tracking outputs/tracking`.

5. **Replay the baseline.** Set `demonstration` in [configs/controller.yaml](configs/controller.yaml) and `scene_variation.fit_demonstration` in [configs/environment.yaml](configs/environment.yaml) to `outputs/reference.json`. Select `baseline` with comparison off and run `python -m environment.run`.

The Unitree G1 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0059d4335f8156206f63a35662313385f7ad6d74/unitree_g1). The repository includes its [licence](assets/menagerie/unitree_g1/LICENSE).
