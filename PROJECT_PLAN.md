# Project plan: demonstration-driven humanoid manipulation

## Current implementation

- `environment/`: one shared fixed-base native G1 scene and physical stepping.
- `controller/`: modular ORION RGB pipeline with concise method/difference docstrings.
- `rl/`: residual Gymnasium adapter, reward, configurable SB3 PPO and paired evaluation.
- Three active configs: environment, controller and RL.
- Old engineered controller and runtime guard apparatus removed.
- Calibration, recordings, annotations and frozen demonstration preserved; active
  processed inputs live under `data/demonstration/`.
- Native limits/gains/contact inputs retained; no invented hardware limits.
- Position, mass, friction and size variation supported by YAML.
- Shared interactive viewer retained under `environment/visualization/`.

## Order of work

Completed: verified reaching/handoff/sampling corrections, 160 tests and three
40-case exposed benchmarks. The original paired benchmark improves from 0/40 to
38/40 successes. The new valid-geometry size benchmark scores 16/40; remaining
failures are retained. Source/configuration and results are frozen under
`outputs/baseline_benchmark/`. See README for the separate benchmark populations.

Completed RL preparation:

- Fourteen native-bound arm/finger residuals and 129 shared actor/critic observations.
- Configurable success/potential reward, actor/critic networks, PPO and normalization.
- Same physics, nominal controller and success criteria; zero residual verified against the full baseline trace.
- One training run per invocation, using the YAML seed and a private RNG.
- Development and final-test cases generated from configurable consecutive seeds/counts (currently 40 and 500), without prepared case JSON inputs.
- Removed development JSON files remain recoverable from `outputs/baseline_benchmark/source.zip`; historical benchmark reports are preserved.
- Baseline and policy share the generated cases; evaluation records actual cases/settings/provenance. Experimenters choose seeds and train/test separation.
- Deterministic paired evaluation with frozen normalization and all planning failures retained.
- Configurable periodic validation interval, seed and episode count, isolated from training randomness/state.
- Independent checkpoint interval and best-by-success policy/statistics bundles.
- Construction, reward and interface checks without policy learning.

Next: approve the local runtime budget, then launch an initial PPO experiment.
Use development results for decisions; retain the final test until model selection
is complete. Compare physical success, not reward alone, on the selected cases.

The previous prepared PPO adapter/checkpoints are not compatible or supported.
No task PPO training is currently authorized or launched.

See [README](README.md) for commands and
[the paper comparison](ORION_IMPLEMENTATION_COMPARISON.md) for method boundaries.
