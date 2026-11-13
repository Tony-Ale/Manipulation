"""Small PointNet-style shared point MLP + max pooling, not a pretrained model.

Qi et al., PointNet (2017): https://arxiv.org/abs/1612.00593
We concatenate physical-scale object geometry with the selected numerical state.
"""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class GeometryFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space, point_layers):
        super().__init__(observation_space, observation_space["state"].shape[0] + point_layers[-1])
        layers, width = [], 3
        for output in point_layers:
            layers.extend([torch.nn.Linear(width, output), torch.nn.ReLU()])
            width = output
        self.points = torch.nn.Sequential(*layers)

    def forward(self, observations):
        geometry = self.points(observations["geometry"]).amax(dim=1)
        return torch.cat([observations["state"], geometry], dim=1)
