"""Measure complete learning curves;90percent is the final goal, not an early gate."""
import json
import math
from pathlib import Path
from rl.callbacks import isolated_randomness
from environment.config import write_json
from outputs.mug_clean_fresh_20261103.snapshot_eval import evaluate
from .run import Callback


class GoalCallback(Callback):
    stop_at_goal = True

    def _evaluate(self,checkpoint=None):
        if self.stop_at_goal and getattr(self,'goal_reached',False):
            return self.last_result
        path=self.output/'checkpoints'/f'step_{self.num_timesteps:09d}'
        checkpoint=Path(checkpoint) if checkpoint is not None else (
            path if path.exists() else self._save_checkpoint())
        directory=self.output/'evaluations'/f'step_{self.num_timesteps:09d}'
        target=math.ceil(.9*len(self.cases))
        with isolated_randomness():
            evaluate(self.output,self.cases,directory,'current',self.model.grasp_generator,
                     checkpoint=checkpoint)
        result=json.loads((directory/'summary.json').read_text())
        current=result['policies']['current']
        complete=current['count']==len(self.cases)
        result.update(expected_scenes=len(self.cases),observed_scenes=current['count'],
            target_successes=target,maximum_possible_successes=len(self.cases)-(current['count']-current['successes']),
            status='complete' if complete else 'incomplete')
        write_json(directory/'summary.json',result)
        self.logger.record('eval/observed_scenes',current['count'])
        self.logger.record('eval/observed_successes',current['successes'])
        self.logger.record('eval/maximum_possible_successes',result['maximum_possible_successes'])
        if complete:
            self.logger.record('eval/success_rate',current['success_rate'])
            if current['success_rate']>self.best_success:
                self.best_success=current['success_rate']
                write_json(self.output/'best.json',dict(path=checkpoint.relative_to(self.output).as_posix(),
                    training_steps=self.num_timesteps,success_rate=self.best_success))
        self.goal_reached=complete and current['successes']>=target
        self.last_eval_step,self.last_result=self.num_timesteps,result
        return result

    def _on_step(self):
        return super()._on_step() and not (self.stop_at_goal and getattr(self,'goal_reached',False))

    def _on_training_end(self):
        super()._on_training_end()
        if not getattr(self,'goal_reached',False):
            # The final optimizer update follows the periodic100k snapshot.
            # Let the existing trainer evaluate its distinct post-update bundle.
            self.last_eval_step=None
