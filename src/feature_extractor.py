"""Architecture from https://minigrid.farama.org/content/training/."""

import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MinigridFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        channels, height, width = observation_space.shape
        if (height, width) != (7, 7) or channels not in (3, 6, 12):
            raise ValueError("Expected channel-first symbolic observations (3*K, 7, 7)")
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 16, (2, 2)), nn.ReLU(),
            nn.Conv2d(16, 32, (2, 2)), nn.ReLU(),
            nn.Conv2d(32, 64, (2, 2)), nn.ReLU(), nn.Flatten(),
        )
        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, channels, height, width)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations):
        return self.linear(self.cnn(observations))
