No action-mapping or reward arithmetic bug was demonstrated. All 132 original/probe trials reconstruct their returns consistently. All 34 approach-only probes preserve grasp and finger targets exactly while shifting the planned pregrasp 5 mm. Measured native clipping is zero.

The existing interface contains successful actions for all five selected stochastic-training failures:

| Trial | Object | Successful diagnostic action | Original return | Successful return |
|---|---|---|---:|---:|
| 475 | Cup | Approach +x, 5 mm | -0.706 | 1.450 |
| 15 | Cup | Bounded deeper seating | -0.623 | 1.444 |
| 12 | L-block | Bounded deeper seating | -0.814 | 1.346 |
| 28 | L-block | Combined existing edits | -0.744 | 1.423 |
| 53 | Bottle | Zero residual, mode 0 | -0.729 | 1.484 |

The first four retain their sampled modes; bottle mode 2 was not locally rescued. These are diagnostic actions, **not a learned policy or a 100% success estimate**. Controls preserve 15/16 single-probe successes. Final-policy and reference replays each succeed on 3/5 selected scenes, exchanging one rescue and one regression. The development result remains 74/100 versus 73/100, without passing its improvement gate.

Required reporting distinguishes sampled versus deterministic actions, requested versus executed modes, direct versus fallback outcomes, and partial versus complete holds. More independent training decisions or coordinated exploration remain hypotheses requiring bounded paired tests. No new head, force change, depth penalty, or terminal-reward reweighting is established as necessary; improved learning has not been demonstrated.
