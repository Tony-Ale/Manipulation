# Shared viewer

Set `viewer.mode` in `configs/environment.yaml` to `live`, `record`, `both`
or `"off"`, then run `python -m environment.run`.

P pauses/resumes. N advances one controller tick. Native mouse controls orbit,
pan and zoom. Closing the window records an interruption, not task success.
A viewer slowdown never skips physics steps.

The viewer uses isolated display copies. Camera controls and mouse perturbations
cannot change the executing simulation. This is inspection, not teleoperation.

All camera, timing, recording and display settings are in the environment YAML.
The run output directory contains the video and visualization metadata.
Other consumers use the same `Visualizer(model, data, config, output)`,
calling `before_step`, `update` and `close`; `frame` returns an RGB image.
