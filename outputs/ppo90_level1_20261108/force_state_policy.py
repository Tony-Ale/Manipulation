"""Force prediction from live robot/contact state, without copying past force.

The task actor/critic retain the complete observation. Only the gripping MLP
omits previous finger actions, a potential imitation shortcut (de Haan2019;
Wen2020). Same14 controls, no force rule, fewer448 input weights.
"""
import torch
from .structured_noise import StructuredPolicy


class CurrentForceState(torch.nn.Module):
    def __init__(self,base):
        super().__init__()
        first=base[0]
        replacement=torch.nn.Linear(first.in_features-7,first.out_features,
                                    device=first.weight.device,dtype=first.weight.dtype)
        with torch.no_grad():
            replacement.weight.copy_(torch.cat((first.weight[:,:112],first.weight[:,119:]),dim=1))
            replacement.bias.copy_(first.bias)
        self.base=torch.nn.Sequential(replacement,*list(base)[1:])

    def forward(self,features):
        return self.base(torch.cat((features[:,:112],features[:,119:]),dim=1))


class ForceStatePolicy(StructuredPolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with torch.random.fork_rng(devices=[]):
            self.force_net=CurrentForceState(self.force_net)
        self.optimizer=self.optimizer_class(self.parameters(),lr=self.optimizer.param_groups[0]['lr'],
                                             **self.optimizer_kwargs)
