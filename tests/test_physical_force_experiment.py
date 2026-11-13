"""The experimental force branch omits its own last command consistently."""
import torch
from outputs.acquisition_units_fresh_20261103.physical_force import PhysicalForce


def test_force_input_mask_preserves_other_inputs_and_reloads():
    base = torch.nn.Sequential(torch.nn.Linear(267, 8), torch.nn.Tanh())
    force = PhysicalForce(base)
    x = torch.randn(4, 267, requires_grad=True)
    altered = x.detach().clone()
    altered[:, 112:119] += 100.
    torch.testing.assert_close(force(x), force(altered), rtol=0, atol=0)
    force(x).sum().backward()
    assert torch.count_nonzero(x.grad[:, 112:119]) == 0
    assert torch.count_nonzero(x.grad[:, :112]) > 0
    restored = PhysicalForce(torch.nn.Sequential(torch.nn.Linear(267, 8), torch.nn.Tanh()))
    restored.load_state_dict(force.state_dict())
    torch.testing.assert_close(force(x), restored(x), rtol=0, atol=0)
