# Continuous impedance result

Completed PPO updates through **3,072 steps**.

| Training at matched steps | Successes / episodes |
|---|---:|
| New interface | 4/12 |
| Saved contact-input reference | 5/9 |

Training is stochastic and policies change. The contact-input reference also used a protected, supervised force initialization; this candidate is a fresh zero actor. The initial-versus-final comparison below measures PPO learning within the new interface.

| Object | New training | Reference training |
|---|---:|---:|
| bottle | 1/1 | 1/1 |
| cup | 0/2 | 0/1 |
| l_block | 0/3 | 1/3 |
| triangular_prism | 3/6 | 3/4 |

New training failures: {'missed_pickup': 5, 'object_lost': 3}.
Reference training failures: {'missed_pickup': 3, 'timeout': 1}.

The complete paired initial/final 100-scene evaluation is not yet available.
