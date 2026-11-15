# Main experimental pipeline

Choose the unloaded-finger correction in this directory's `controller.yaml`.

```yaml
unloaded_finger_correction: merged
```

- `merged` is the default. It removes unloaded flexion restoration after contact projection.
- `reference` selects the earlier reference-posture correction.
- `"off"` selects the original pressure controller. Quote this YAML value.

- Training and checkpoint evaluation share the same scoped correction.
- `evaluate.py` applies it when evaluating saved checkpoints independently. Loading policy weights alone does not install the correction.
- `--finger-correction merged|reference|off` overrides the YAML selection. `--controller-config` selects another experimental YAML file. `--original-control` remains an alias for `off`.
- The default merged run directory ends in `_unloaded_effort_merged`. `--run-id` selects a new directory.
- Run metadata records the selected variant and its source hash. Evaluation uses that saved selection, with explicit overrides available.
- Older saved Boolean metadata maps enabled to `reference` and disabled to `off`. Runs without variant metadata use the experimental YAML default.
- Each standalone evaluation variant has a separate output directory and identity check.

The earlier reference correction rescued six of 22 failed scenes. The merged correction rescued those same six scenes in the paired replay. Both failed the extra regression control, seed 96045.
