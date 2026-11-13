# Production controller

The defaults follow the setup that scored **92/100** on the existing benchmark.
That is a measured result for the saved pair, not a guarantee for every fresh run
or for unseen scenes. Fresh production training does not import experiment modules.

## Fresh training

1. Collect 128 usable baseline successes, balanced across active object families.
   Collection uses analytical grasps, analytical effort and analytical placement.
   Only successful episodes supply generator labels. The opening posture must
   clear the table by 0.5 mm and avoid object/container penetration, at both the
   requested and native-IK-recovered poses. This is a data rule, not an online gate.
2. Train a fresh four-mode grasp-and-placement generator. Hold out approximately
   25% of scenes per family, keeping each scene's surface variants together.
   Fit target scaling on training labels only. Check family-balanced holdout loss
   every 50 epochs, stop after ten unimproved checks or 3,000 epochs, and restore
   the best weights with their matching optimizer and shuffle state.
3. Initialize the same PPO actor's effort branch from successful baseline effort
   records, using supervised rate 3e-4 and held-scene stopping. Calibration sets
   exploration in the existing action units without changing mean commands.
4. PPO uses rate 1e-4, two epochs, 1,024-step rollouts and batch size 256. During
   the first 12,288 actions, force features, grip output and pre-contact finger
   corrections learn. Afterwards force features freeze; grip output and finger
   corrections continue learning alongside arm/release corrections. The baseline
   supplies arm motion throughout. This learning-stage switch is separate from
   the controller's physical position/effort switching.
5. Store accepted successful PPO labels with their scene metadata. Replay starts
   at capacity 500 and grows rather than discarding labels. At the first completed
   PPO update at or after 50k, fit one fresh generator on the expanded replay using
   the same early stopping. Keep the ongoing physical plan, PPO weights, optimizer
   and random streams intact. The new generator applies to subsequent resets.
   There is no further periodic or final generator fit.

Generator labels contain initial surface points/normals and scene context,
object-relative wrist pose, measured three-inner-pad finger posture, pre-closure
opening, closing endpoint and wrist-in-container placement just before release.
PPO corrections can therefore enter successful labels. Failed episodes do not
train the generator. Its ranking head predicts which mode resembles a successful
label; it is not trained on physical failure labels.

## Execution

- Generate four ranked grasp-and-placement options. Use the first with a feasible
  native plan; try the next when planning fails. There is no pose fitter or silent
  analytical fallback. Planning-quality rejection and acquisition verification
  are off by default; native IK, collision planning and joint limits remain.
- The approach avoids the object when both free-space endpoints are clear.
  Intended-contact endpoints retain their existing handling.
- One actor outputs 14 corrections: seven arm and seven finger components.
  Fingers use position units before acquisition, effort while gripping and
  position corrections for release. Each decision holds its selected action mode.
- Native servo inversion applies learned effort within existing limits. Gravity
  compensation, damping and posture restoration remain analytical. Active squeeze
  is learned; the analytical preload belongs to baseline collection.
- PPO receives 203 raw state features plus 128 object-local points. The generator
  has its own surface encoder. Observation and reward normalization remain off.
- Grasp rewards retain pad-pose, three-finger contact, load/support and relative
  sliding/rotation guidance throughout required holding. Timed acquisition does
  not remove that guidance. Success still requires containment, support, release,
  uprightness, low motion and sustained stability.

## Saving and commands

Bootstrap checkpoints retain collection progress, labels, scene metadata, scaling,
early-stopping state and optimizer/RNG state. Paired PPO checkpoints also save the
policy optimizer, generator and environment random streams. Save separate pairs
before and after the 50k refresh. Exact-step periodic snapshots and final
post-update bundles have different names. The default validation evaluates the
exact 100k snapshot; the final rollout-tail bundle is retained separately.

Set `grasp_generator.resume` to a bootstrap file or complete paired checkpoint.
`total_timesteps` is the overall target. Resumption starts a new physical episode;
it does not recreate an unfinished episode or partial rollout. Selected configs
are copied into the run folder.

- `python -m rl.training`: baseline collection, generator/effort pretraining, PPO.
- `python -m rl.evaluate`: evaluate the configured saved pair.
- `python -m environment.run`: view the configured controller and scene.
