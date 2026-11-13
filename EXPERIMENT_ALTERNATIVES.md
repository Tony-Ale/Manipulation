# Design alternatives we tested

“Original” means the control used for that comparison. The setup changed over
time. Repeated runs are grouped below; some trials were stopped early.

## Planning and control

| Design choice | Original design | Alternative tested |
|---|---|---|
| Grasp search | Test candidate pickups in simulation. | Rank candidates using geometry and IK, without pickup tests. |
| Grasp generation | Search object surfaces for a grasp. | Train a supervised network to generate wrist and finger targets. |
| Grasp selection | Choose using geometric quality scores. | Train PPO to choose among generated grasps. |
| Grasp acquisition | Close fingers along the planned motion. | Coordinate three inner-finger contacts, build pressure, then verify before lifting. |
| Grip strength | Calculate grip preload analytically. | Let the existing PPO learn gripping effort. |
| Finger actions | Use effort corrections throughout. | Use position corrections before acquisition, then effort corrections. |
| Protecting skills | Train gripping and arm corrections together. | Freeze the reliable grip while training arm/release corrections. |
| Action mapping | Positive and negative actions use their available native joint range. | Use a symmetric mapping in both directions. |
| Release timing | Open and withdraw together. | Choose a withdrawal delay from opening-sweep geometry. |
| Placement | Use the transferred target and the first valid sampled yaw. | Search for a reachable, contained placement using geometry and constrained IK. |

## Observations and networks

| Design choice | Original design | Alternative tested |
|---|---|---|
| Observation statistics | Update normalization statistics during training. | Fit the statistics once and freeze them. |
| Observation normalization | Normalize numerical observations. | Feed raw observations without normalization. |
| Object identity | Describe objects through geometry and dimensions. | Also supply a one-hot object-type vector. |
| Numerical-state encoding | Join raw numerical state with encoded points. | Encode numerical state with its own small network before joining. |
| Point encoder depth | Point layers `[32, 64]`. | Add a layer: `[32, 32, 64]`. |
| Actor/critic depth | Two hidden layers: `[128, 128]`. | Three hidden layers: `[128, 128, 128]`. |

## Rewards and training

| Design choice | Original design | Alternative tested |
|---|---|---|
| Progress reward | Reward changes in task potential. | Test direct alignment, retention and placement-quality rewards. |
| Grasp reward | Rely mainly on task progress and success. | Explicitly reward inner-finger pose, three-finger contact and grasp security. |
| Slip penalty | Penalize lost contact. | Also penalize relative object/hand sliding and rotation. |
| Dropped object | Continue the episode after a drop. | End the episode and give a negative drop penalty. |
| PPO epochs | Four passes over each rollout. | Two passes or one pass. |
| Learning rate | Use the reference learning rate. | Test lower rates and PPO's default `3e-4`. |
| KL stopping | Stop updates at the reference KL limit. | Raise the limit or disable it. |
| Exploration amount | Use the reference action noise. | Double exploration or increase the initial standard deviation. |
| Exploration pattern | Sample ordinary Gaussian action noise. | Use state-dependent, correlated noise: gSDE. |
| PPO frequency | PPO acts at 20 Hz. | Test 10 Hz, 50 Hz and 100 Hz. |
| Baseline frequency | Baseline runs at 100 Hz. | Run both baseline and PPO at 20 Hz. |
| Imitation | Train with ordinary PPO updates. | Add baseline imitation or replay the agent's own useful actions. |
| Training objects | Train on cartons or the full configured mixture. | Test cup/mug-focused training and a mixture without bottles. |

These are tested alternatives, **not a list of current defaults or proven
improvements**. They used different scenes and settings, so their scores cannot
all be compared directly.

The latest verified experiment keeps learned grip force and adds analytical
placement-region planning: **46/50 overall, including 8/12 mugs**. Production was
left unchanged.

## Experiment records

- [Normalization and pipeline checks](outputs/pipeline_validation/REPORT.txt)
- [Network depth and PPO epochs](outputs/encoder_epoch_study/REPORT.txt)
- [Reward alternatives](outputs/reward_iteration/REPORT.txt)
- [Object-type observations](outputs/object_type_study/REPORT.txt)
- [Neural grasp generation](outputs/supervised_grasp_generation_20261101/RESULTS.txt)
- [Learned-force placement result](outputs/learned_force_placement_20261102/RESULTS.md)
