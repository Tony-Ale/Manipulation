"""Fresh task-priority Adam displacement experiment and final 100-scene evaluation."""
import argparse
import json
import time
from unittest.mock import patch

import numpy as np
import torch

from environment.config import write_json
from rl.callbacks import isolated_randomness
from outputs.mug_clean_fresh_20261103 import snapshot_eval
from outputs.protected_force_20261109 import acquisition_credit12k as runner
from outputs.protected_force_20261109 import merged50k as shared
from outputs.protected_force_20261109.grasp_quality50k import OBJECTIVE, PhysicalEpisodes
from outputs.protected_force_20261109.ik_continuity.train200k import TrainingEnv
from .comparison import (OUT, REFERENCE, STEPS, CHECKPOINT, assert_initial_equivalent,
                         assert_reference_inputs, compare, outcomes, read, records)


class PriorityEpisodes(PhysicalEpisodes):
    """Keep existing episode evidence and report the completed update every rollout."""
    def __init__(self):
        super().__init__()
        self.reference_rows = records(REFERENCE/'episodes.jsonl')
        self.reported_step = 0
        self.started = time.monotonic()

    def _on_step(self):
        before = len(self.rows)
        result = super()._on_step()
        for index in range(before, len(self.rows)):
            if index < len(self.reference_rows):
                assert self.rows[index]['case'] == self.reference_rows[index]['case'], 'Scene stream changed'
                if self.rows[index]['step'] <= self.model.n_steps:
                    assert self.rows[index] == self.reference_rows[index], 'First rollout changed before any PPO update'
        return result

    def report(self):
        if not self.num_timesteps or self.reported_step == self.num_timesteps:
            return
        metrics = {key: float(value) for key, value in self.logger.name_to_value.items()
                   if isinstance(value, (int, float, np.number)) and
                   (key.startswith(('priority/', 'task_priority/')) or
                    key in ('train/policy_gradient_loss', 'train/local_policy_loss',
                            'train/value_loss', 'train/local_value_loss', 'train/approx_kl'))}
        row = dict(step=self.num_timesteps, elapsed_seconds=time.monotonic()-self.started,
            overall=outcomes(self.rows), last100=outcomes(self.rows[-100:]), metrics=metrics)
        shared.append_record(shared.OUT/'training_progress.jsonl', row)
        concise = {key: value for key, value in metrics.items()
                   if not key.startswith(('priority/', 'task_priority/')) or key.endswith('_projected')}
        recent = row['last100']
        by_object = ','.join(f"{kind}:{values['successes']}/{values['episodes']}"
                             for kind, values in recent['by_object'].items())
        print(f"PROGRESS step={self.num_timesteps}/{self.model._total_timesteps} last100={recent['successes']}/{recent['episodes']} "
              f"missed_pickup={recent['failures'].get('missed_pickup', 0)} "
              f"object_lost={recent['failures'].get('object_lost', 0)} by_object={by_object} "
              f"metrics={json.dumps(concise, sort_keys=True)}", flush=True)
        self.reported_step = self.num_timesteps

    def _on_rollout_start(self):
        self.report()

    def _on_training_end(self):
        self.report()


def main():
    # Lazy import keeps --check-inputs entirely offline and independent of training.
    from .algorithm import TaskPriorityPPO

    torch.set_num_threads(1)
    setup = assert_reference_inputs()
    if OUT.exists():
        raise FileExistsError(f'Refusing to overwrite the isolated run: {OUT}')
    evaluate, rollout = snapshot_eval.evaluate, snapshot_eval.rollout
    original_verify, original_train = runner.verify, TaskPriorityPPO.train
    evaluation_output = OUT/'evaluations'/CHECKPOINT
    started = time.monotonic()
    algorithm_description = ('TaskPriorityPPO: project the auxiliary-induced Adam parameter displacement '
                             'with full-task and holding-task priority')
    objective = dict(OBJECTIVE, carrying_ik_continuity=True, continuity_weight_scale=10.,
        ppo_algorithm=algorithm_description,
        actor_update_rule='One unchanged 14-action actor; project the difference between the combined Adam '
            'parameter displacement and a same-state task-actor-only Adam displacement',
        reference_update='Same current parameters and Adam state; exclude only the auxiliary actor loss, '
            'retain both critics and entropy, and apply the same global gradient clipping',
        optimizer_state='Retain Adam moments from the ordinary combined gradient; apply the projection '
            'as a correction to the parameter displacement',
        priority_limit='First-order constraints on the auxiliary-induced displacement; no guarantee of '
            'historical task-only momentum, total-step descent, or physical success',
        checkpoints=[STEPS], evaluation_scenes=100, evaluation_order='After the final PPO update',
        reference=str(REFERENCE), reference_checkpoint=CHECKPOINT, reference_evaluation_successes=62,
        priority='Constrain the auxiliary-induced Adam displacement against full-task and holding-task loss directions')

    def verify(*args, output, **kwargs):
        original_verify(*args, output=output, **kwargs)
        checks = read(output/'contracts.json')
        checks.update(assert_initial_equivalent(output, args[0]))
        write_json(output/'contracts.json', checks)
        write_json(output/'evaluation_cases.json', setup['cases'])
        print('INITIAL VERIFIED: policy, local critic, optimizer, normalizer, generator, RNG, scene configuration match', flush=True)

    def reference():
        rows = [row for row in records(REFERENCE/'episodes.jsonl') if row['step'] <= STEPS]
        return dict(source=str(REFERENCE), steps=STEPS, **outcomes(rows),
                    comparison='First 50,176 reference decisions; final fixed 100 scenes scored 62 successes')

    def record_physical(factory, case, predict):
        info = rollout(factory, case, predict)
        shared.append_record(evaluation_output/'physical_episodes.jsonl', dict(
            step=STEPS, case=case, success=info['success'], status=info['status'],
            reason=info.get('terminal_failure_reason'), **info['physical_outcome']))
        return info

    def train(model):
        original_train(model)
        if model.num_timesteps != STEPS:
            return
        checkpoint = OUT/'checkpoints'/CHECKPOINT
        if not checkpoint.exists():
            shared.save(model, model.get_env(), CHECKPOINT)
        assert read(checkpoint/'manifest.json')['status'] == 'complete'
        assert read(checkpoint/'manifest.json')['actual_timesteps'] == STEPS
        if (OUT/'cancel_evaluation.json').exists():
            print('Final checkpoint saved; evaluation cancelled by user.', flush=True)
            return
        print(f'EVAL START {STEPS}: all 100 fixed scenes', flush=True)
        eval_started = time.monotonic()
        with (isolated_randomness(), patch.object(snapshot_eval, 'ResidualEnv', TrainingEnv),
              patch.object(snapshot_eval, 'rollout', record_physical)):
            evaluate(OUT, setup['cases'], evaluation_output, 'policy', model.grasp_generator,
                     checkpoint=checkpoint)
        result = read(evaluation_output/'summary.json')['policies']['policy']
        assert result['count'] == 100, 'Final evaluation must complete all 100 scenes'
        write_json(OUT/'evaluation_status.json', dict(status='complete', steps=STEPS,
            scenes=100, successes=result['successes'], elapsed_seconds=time.monotonic()-eval_started))
        print(f"EVAL COMPLETE {STEPS}: {result['successes']}/100", flush=True)

    with (patch.object(runner, 'AcquisitionPPO', TaskPriorityPPO),
          patch.object(runner, 'verify', verify), patch.object(runner, 'historical_screen', reference),
          patch.object(TaskPriorityPPO, 'train', train), patch.object(shared, 'Episodes', PriorityEpisodes)):
        runner.main(steps=STEPS, output=OUT, env_class=TrainingEnv, objective=objective)
    manifest = read(OUT/'manifest.json')
    if (OUT/'cancel_evaluation.json').exists():
        manifest.update(status='training_complete_evaluation_cancelled',
            ppo_algorithm=algorithm_description, evaluations_complete=[],
            elapsed_seconds=time.monotonic()-started)
        write_json(OUT/'manifest.json', manifest)
        write_json(OUT/'evaluation_status.json', dict(status='cancelled_by_user', steps=STEPS, scenes=0))
        return
    manifest.update(status='complete', ppo_algorithm=algorithm_description,
        evaluations_complete=[STEPS], elapsed_seconds=time.monotonic()-started)
    write_json(OUT/'manifest.json', manifest)
    # The underlying runner writes its deferred marker after our post-update evaluation.
    evaluation = read(evaluation_output/'summary.json')['policies']['policy']
    write_json(OUT/'evaluation_status.json', dict(status='complete', steps=STEPS, scenes=100,
        successes=evaluation['successes']))
    report = compare(OUT)
    print(json.dumps(dict(run=str(OUT), status='complete', steps=STEPS,
        candidate_successes=evaluation['successes'], reference_successes=62,
        gained=report['evaluation']['gained_seeds'], lost=report['evaluation']['lost_seeds']), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='Validate reference inputs only; no warm-up, training or rollout')
    args = parser.parse_args()
    if args.check_inputs:
        assert_reference_inputs()
        print('Matched reference inputs and 100-scene order verified; no run started.')
    else:
        # Keep an importable callback identity in saved checkpoints.
        from outputs.protected_force_20261109.task_priority.run import main as run
        run()
