"""Reuse headless failure views and record rewards at their existing tick calls."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import rl.env as adapter
from outputs.multimode_fresh_20261103 import review_final, view_loss

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name
OBJECTIVE = []
COLUMNS = ('source_time', 'policy_step', 'pose', 'contacts', 'retention', 'security',
           'acquired', 'hold_required', 'secure_grasp', 'contact_loss', 'slip')


class RewardViewedEnv(view_loss.ViewedEnv):
    def step(self, action):
        original = adapter.grasp_objective
        start = len(OBJECTIVE)

        def measured(terms, settings, **kwargs):
            result = original(terms, settings, **kwargs)
            OBJECTIVE.append([self.source_time, self.policy_steps, terms['reach'],
                terms['finger_fraction'], terms['grasp_retention'], terms['grasp_security'],
                kwargs['acquired'], kwargs['hold_required'],
                result['secure_grasp'], result['contact_loss'], result['slip']])
            return result

        with patch.object(adapter, 'grasp_objective', measured):
            result = super().step(action)
        ticks = np.asarray(OBJECTIVE[start:])
        if len(ticks):
            expected = (ticks[:, -3:] * (self.control_gamma ** np.arange(len(ticks)))[:, None]).sum(0)
            actual = [result[-1]['reward_terms'][name] for name in COLUMNS[-3:]]
            np.testing.assert_allclose(expected, actual, rtol=1e-10, atol=1e-12)
        return result


def main():
    ordinary_review = view_loss.review

    def measured_review(case, output, **kwargs):
        OBJECTIVE.clear()
        result = ordinary_review(case, output, **kwargs)
        np.savez_compressed(output / 'objective.npz', measurements=np.asarray(OBJECTIVE), columns=COLUMNS)
        return result

    with patch.object(view_loss, 'ViewedEnv', RewardViewedEnv), patch.object(view_loss, 'review', measured_review):
        review_final.review_failures(RUN, ROOT, 50176)


if __name__ == '__main__':
    main()
