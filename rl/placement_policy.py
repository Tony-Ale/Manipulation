"""Actor outputs and placement readout for the analytical grasp controller."""
import torch


class ActionPair:
    """Product of the native 14-action distribution and the active placement action."""
    def __init__(self, native, offset, active):
        self.native, self.offset, self.active = native, offset, active

    def get_actions(self, deterministic=False):
        xy = self.offset.get_actions(deterministic)
        return torch.cat((self.native.get_actions(deterministic), xy * self.active[:, None]), dim=1)

    def log_prob(self, actions):
        return self.native.log_prob(actions[:, :14]) + self.active * self.offset.log_prob(actions[:, 14:])

    def entropy(self):
        return self.native.entropy() + self.active * self.offset.entropy()


class PlacementReadout(torch.nn.Linear):
    """Placement geometry prediction plus a learned task correction."""
    def __init__(self, width):
        super().__init__(width, 2)
        self.geometry = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.ReLU(),
                                            torch.nn.Linear(32, 1))

    def geometric_shift(self, margins):
        # The same mapping applies to both axes in aperture-normalized units.
        return self.geometry(margins.reshape(-1, 2, 2)).squeeze(-1)

    def forward(self, features):
        # The first four placement fields follow the actor output. Bound the
        # geometric prediction in normalized action units before adding PPO.
        return super().forward(features) + self.geometric_shift(features[:, -11:-7]).clamp(-.95, .95)
