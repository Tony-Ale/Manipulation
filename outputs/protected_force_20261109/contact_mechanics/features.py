"""Contact input for the existing task networks, with unchanged force warm-up."""

import torch

from rl.features import GeometryFeatures


class ContactFeatures(GeometryFeatures):
    """Add measured contact features without widening the legacy representation.

    A zero projection preserves every initial actor/critic activation. The
    protected force encoder receives its own frozen zero projection when the
    existing MergedPolicy copies this extractor. Legacy teacher samples and
    verification banks may omit contact_patch entirely.
    """

    def __init__(self, observation_space, point_layers):
        super().__init__(observation_space, point_layers)
        shape = observation_space['contact_patch'].shape
        if len(shape) != 1 or shape[0] <= 0:
            raise ValueError('contact_patch must be a nonempty feature vector')
        # A parameter, rather than nn.Linear, avoids SB3's recursive orthogonal
        # initialization replacing zero weights and consuming the legacy RNG
        # stream. This is a bias-free linear projection with no random draws.
        self.contact_projection = torch.nn.Parameter(torch.zeros(self.features_dim, shape[0]))

    def forward(self, observations):
        features = super().forward(observations)
        if 'contact_patch' not in observations:
            return features
        return features + torch.nn.functional.linear(
            observations['contact_patch'], self.contact_projection)
