# Experiments you set as goals

Only explicit goal-based work is listed. Smaller tuning trials and diagnostics
are grouped under their parent goal.

| Your goal | Original design | Alternative tested |
|---|---|---|
| Improve on the baseline and reach at least 70% success. | Baseline plus residual PPO. | Learned grasp selection, verified pickup, and placement/release corrections. |
| Fix grasp planning and acquisition while preserving the successful setup. | Existing grasp search and acquisition checks. | Broader geometry search and coordinated, contact-verified three-finger closure. |
| Make IK and grasp planning faster without reducing quality; aim for roughly 45 minutes per 50k steps. | Repeated IK fits and geometry calculations. | Reuse IK results, collision calculations and hand fits. |
| Generate grasps with a neural network; retain at least 90% success on the fixed controller-success cases. | Analytical grasp generation. | A supervised network predicts wrist and finger targets. |
| Learn grip force using the existing agent; achieve at least 70% evaluation success. | Analytical grip-force allocation. | The existing PPO supplies gripping effort; no separate force agent. |
| Fix mugs using learned force: more than 37/50 overall and at least 7/12 mugs. | Analytical demonstration-based placement with limited yaw checks. | Analytical search for a reachable, contained placement, retaining learned force. |

These are the goals and approaches tested—not a claim that every target was met.
