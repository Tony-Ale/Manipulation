"""Private grasp-and-hold screen; evaluation requires a later decision."""
from pathlib import Path
from . import acquisition_credit12k as runner
from .grasp_hold_credit import GraspHoldEnv


OUT = Path('runs/merged_grasp_hold_credit_fresh12k_20261112')
OBJECTIVE = dict(name='grasp_and_hold',
    grasp_hold_reward='Current three-part grasp quality integrated over active time / episode duration, discounted potential difference, pregrasp disturbance cost, and the existing terminal failure penalty before local end; no running minimum or terminal bonus',
    approach_disturbance='World object linear/angular speed divided by existing placement speed tolerances; z/(1+z), integrated per executed controller tick / approach duration before the existing grasp-start command',
    boundary='Existing holding_failure.release_started latch for intended release inside the container, or earlier episode termination',
    quality_sampling='Policy-step endpoint quality; previous quality on a release-crossing step; only executed holding ticks count',
    episode_metric='grasp_hold_return: undiscounted sum of local rewards, not a lift-quality certificate')


def main(*, steps=12288, output=None):
    runner.main(steps=steps, output=OUT if output is None else output,
                env_class=GraspHoldEnv, objective=OBJECTIVE)


if __name__ == '__main__':
    from outputs.protected_force_20261109.grasp_hold12k import main as run
    run()
