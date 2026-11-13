# Protected force pilot

25,600 PPO steps; same50 scenes. Production unchanged.

- Correction on: 31/50; off: 27/50.
- Rescued 4; lost 0 by enabling learned grip correction.
- Original25k policy: 25/50.
- Supervised gripping reference stayed bit-exact. Generator and supervised initialization were reused from the zero-PPO control; no trained PPO weights were imported.
