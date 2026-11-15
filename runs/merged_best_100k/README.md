# Merged pipeline — best checkpoint

Selected checkpoint: **100,352 steps; 84/100 evaluation successes**.

Native arm/acquisition residuals and protected learned gripping-force reference, with PPO corrections during execution.

Fresh PPO training ran for 200,704 steps after supervised force warm-up. The original baseline force examples were reused unchanged; the pretrained grasp generator remained frozen.

- Objects: bottle, cup, triangular prism, L-block; ±20% size variation; refinement level 1.
- Cup nominal body diameter: **75 mm** (60–90 mm sampled).
- Training: seed **43**, learning rate **1e-4**, **2 PPO epochs**, 1,024-step rollouts.
- Evaluation: the same 100 saved scenes (25 per object) at approximately 50k, 100k, 150k and 200k.
- Evaluation totals in that order: **69 → 84 → 74 → 65/100**. Analytical baseline: **50/100**.

| Object | Selected checkpoint |
|---|---:|
| Bottle | 20/25 |
| Cup | 22/25 |
| Triangular prism | 23/25 |
| L-block | 19/25 |
| **Overall** | **84/100** |

## Local use

Use your existing working project and loader with this bundle's `checkpoints/step_000100352` folder. Keep the checkpoint files together; the root configuration and manifest preserve the run settings. `training_state.pt` is included for resumption.

This is the original seed-43 checkpoint, before the separate seed-50 continuation.
