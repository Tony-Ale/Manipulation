# Separate grasp credit: completed 50k comparison

**Verdict: no clear overall improvement; do not promote this variant.**

Removed only the copied failure penalty from the local grasp objective. The
task still pays -10 for failure and +1 for success. Current pose/contact/security
credit, approach cost and the through-release boundary remain unchanged.
Added physical measurements at opening and episode end, without extra simulation
or contact queries. Production source/configuration files were not changed.

Validation: 46 tests passed. Three full-prefix replays preserved commands,
physical states and task rewards exactly. Recorded within-scene/phase quality
ordering passed 22/22 stable-versus-incomplete and 36/36 stable-versus-slip
comparisons. These checks established implementation correctness, not learning.

Training completed **50,176 steps**, seed 43, LR 1e-4, two PPO epochs, with the
same initial policy, fresh critic/optimizer, generator, force warm-up data,
controller, environment and scene stream as the reference. PPO took about
28 minutes, excluding setup. Initial, 25,600 and 50,176 checkpoints are saved.

## Results

Full training: **91/147 (61.9%)**. The reference completed 144 episodes, so the
fair scene comparison below uses their identical first 144 scene dictionaries.
These are evolving stochastic training results, not held-out evaluation.

| Matched result | Reference | New |
|---|---:|---:|
| Success | 88/144 | 89/144 |
| Bottle | 28/31 | 29/31 |
| Cup | 13/32 | 10/32 |
| L-block | 9/32 | 11/32 |
| Prism | 38/49 | 39/49 |
| Missed pickup | 21 | 21 |
| Object lost | 26 | 28 |
| Timeout | 8 | 5 |
| Execution failure | 1 | 1 |

There were **11 rescues and 10 lost reference successes: net +1**. Cup losses
rose from 8 to 15, despite fewer cup misses. Latest matched 50 scenes improved
25 to 29 successes, entirely from bottles/prisms; cups and L-blocks were unchanged.
Latest matched 20 tied 10–10. New-run L-block success fell from 8/15 before 25.6k
to 3/17 afterward. This does not establish checkpoint forgetting on identical
physical cases, but it provides no evidence of sustained weak-object improvement.

## What the timeout measurements established

- Four timeouts ended inside, supported and released, but settled at 90–120
  degrees of tilt. They did not merely need more settling time.
- One of those prisms was only 7.24 degrees tilted at opening and finished at
  112.95 degrees: a post-opening topple, not necessarily a poor initial pickup.
- The fifth timeout was a cup never physically picked up, outside the container
  at both opening and episode end. Its early missed-pickup trigger did not fire;
  the deadline penalty still did. Endpoint logs do not establish which trigger
  condition remained unmet.

All 147 finished episodes have measurements. Every failed episode received the
task -10. All **392/392** planned optimizer steps ran; final KL .0164, clipping
.2334, task explained variance .354. The frozen force reference and generator
are unchanged; all 82 production source/configuration hashes match.

Removing duplicated failure credit alone did not solve acquisition/retention.
Keep the reference rather than adopt this change or automatically extend training.
The timeout evidence argues against increasing episode length as the next fix.
No physical evaluation or additional run was launched.

Evidence: `comparison.json`, `episodes.jsonl`, `physical_episodes.jsonl`,
`acquisition_episodes.jsonl`, `updates.jsonl`, `contracts.json`, and the initial,
25,600 and final checkpoint directories. Pre-training checks are in
`outputs/protected_force_20261109/grasp_quality_validation/`.
