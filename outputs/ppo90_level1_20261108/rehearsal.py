"""Keep baseline effort demonstrations in the learning loss, never execution.

DAPG motivates continuing demonstration supervision during policy gradients.
This uses native-effort MSE with PPO, not DAPG's likelihood/NPG objective.
"""
from pathlib import Path
from unittest.mock import patch
import torch

import rl.training as training
from rl.ppo import LoggedPPO
from .candidate import DenseEnv, JointPolicy
from .run import main, OUT


def effort_loss(policy, batch):
    features = policy.features_extractor({k:batch[k] for k in ('state','geometry')})
    mean = torch.nn.functional.linear(policy.force_net(features),policy.action_net.weight[7:],
        policy.action_net.bias[7:])*policy.action_net.scale[7:]*policy.force_mean_gain
    effort = mean.clamp(-1,1)*torch.where(mean>=0,batch['positive'],batch['negative'])
    target = batch['action']*torch.where(batch['action']>=0,batch['positive'],batch['negative'])
    return (effort-target).square().mean()


class RehearsalPPO(LoggedPPO):
    def _excluded_save_params(self):
        return [*super()._excluded_save_params(),'effort_examples','effort_rng']

    def train(self):
        if not hasattr(self,'effort_examples'):
            # Match the original warm-up's scene split; holdout scenes remain unseen.
            import json
            report=json.loads((self.run_output/'bootstrap/force_pretraining.json').read_text())
            held=set(report['holdout_seeds'])
            episodes=torch.load(self.run_output/'bootstrap/force_teacher.pt',weights_only=True)
            samples=[s for e in episodes if e['success'] and e['seed'] not in held for s in e['samples']]
            self.effort_examples={k:torch.stack([s[k] for s in samples]).to(self.device)
                for k in ('state','geometry','action','negative','positive')}
            self.effort_rng=torch.Generator().manual_seed(self.seed)
        optimizer=self.policy.optimizer
        original_zero=optimizer.zero_grad
        losses=[]

        def zero_and_rehearse(*args,**kwargs):
            result=original_zero(*args,**kwargs)
            count=len(self.effort_examples['state'])
            indices=torch.randint(count,(self.batch_size,),generator=self.effort_rng).to(self.device)
            batch={k:v[indices] for k,v in self.effort_examples.items()}
            loss=effort_loss(self.policy,batch)
            loss.backward()
            losses.append(float(loss.detach()))
            return result

        optimizer.zero_grad=zero_and_rehearse
        try:
            super().train()
        finally:
            optimizer.zero_grad=original_zero
        self.logger.record('train/effort_rehearsal_mse_nm2',sum(losses)/len(losses) if losses else 0.)


if __name__=='__main__':
    with patch.object(training,'LoggedPPO',RehearsalPPO):
        main(policy_type=JointPolicy,env_type=DenseEnv,run=Path('runs/ppo90_level1_rehearsal_20261108'))
