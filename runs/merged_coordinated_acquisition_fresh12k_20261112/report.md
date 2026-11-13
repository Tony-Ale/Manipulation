The coordinated acquisition experiment is complete. It did not demonstrate a net learning gain and was not promoted.

The private adapter keeps 14 actions: seven arm actions, three finger-closing directions and four finger-shape directions. It preserves native limits and all seven finger degrees of freedom. Reward, generator, arm, gripping effort, release and PPO settings stayed fixed. No fixed closing command was added to training. Production was not changed.

Physical probes: moderate coordinated closure improved eight diagnostic scenes from 4/8 to 6/8 successes, with two stable three-pad pickup rescues and no lost successes. Maximum closure lost a prism success. Four smaller probes confirmed useful pickup corrections and an improved closing/settling reward, although local lift reward was not consistently better. All 28 replay grids were viewed. These interventions establish physical feasibility, not learned performance.

Fresh training finished at 12,288 steps with 20/40 successes (50.0%). The recorded reference reached 20/39 (51.3%) at that step. Initial weights, settings and the common scene sequence matched exactly. On the same first 39 training scenes:

| Object | Coordinated actions | Reference |
|---|---:|---:|
| Bottle | 5/7 | 6/7 |
| Cup | 2/8 | 2/8 |
| L-block | 3/8 | 2/8 |
| Prism | 9/16 | 10/16 |
| Total | 19/39 | 20/39 |

There were three rescues and four losses. This is a small stochastic training comparison, not a matched checkpoint evaluation.

All 96 optimizer steps ran; final KL was 0.0138. Every trainable head changed, while protected force/reference weights stayed identical. On saved observations, acquisition action means changed but remained small; exploration did not collapse. Thus neither skipped updates nor collapsed exploration explains this screen's lack of improvement.

Two prototype interface defects were caught and fixed: previous-action observations retain native units for the force model, and the diagnostic inverse tolerates roundoff at action bounds. All 15 adapter contracts passed.

Decision: retain the reference. No 50k extension or physical policy evaluation was launched. Useful closing corrections exist, but this formulation has not shown that PPO learns enough of them to improve overall success.

Evidence: `training_comparison.json`, `contracts.json`, and the side-study `coordinated_acquisition_probe/summary.json`, `small_closure_probe/summary.json`, and `persistent_acquisition_checks/coordinated_final_policy_change.json` under `outputs/protected_force_20261109`.

Structured finger actions were informed by [CrossDex](https://arxiv.org/abs/2410.02479). That paper does not establish that this particular coordinate basis or covariance choice improves this task.
