# Four-scene cloud check

Use the current project code and this package. This checks the **92 experimental pipeline with the merged unloaded-finger correction**, using the frozen 100,352-step policy. It does not train anything.

The reference files, including the checkpoint, are included through Git. After pulling the project in the cloud, run from the project root:

```sh
python -m controller.build_native
python -m outputs.cloud_reference_20261115.run --output outputs/cloud_reference_20261115/cloud_results.json
```

The runner uses CPU inference, deterministic actions, the saved normalization, all generator modes, and headless simulation. Use a new output filename for each attempt.

Give your cloud agent `local_results.json` and `cloud_results.json`. Ask it to compare the input hashes, correction setting, success, planning status, selected mode, episode reward and final measurements for each scene. Package versions and native-helper availability are recorded too. Investigate meaningful differences before starting cloud training; this small check does not establish overall policy performance.

Files:
- `cases.json`: four complete scene definitions, one per object type.
- `settings.json`: exact environment, controller and RL settings.
- `checkpoint/`: policy, normalization and generator weights.
- `local_results.json`: local reference outcomes and rewards.
- `run.py`: the same replay command for both machines.

Seed 96074 is a known L-block rescue with the correction. The other scenes are the first bottle, cup and prism cases in the balanced bank. Failed outcomes are valid reference results too. Reward is the sum returned by environment steps.

The saved RL settings contain historical training/test paths. This runner does not use those paths; it reads only the bundled checkpoint. The current repository must still supply its robot assets and `data/demonstration/reference.json`. No other training checkpoints or force-teacher data are required.
