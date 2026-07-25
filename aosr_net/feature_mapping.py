import torch
import torch.nn as nn
import numpy as np

class FeatureToOscillatorMapping(nn.Module):
    """
    Module 4.3: Feature-to-Oscillator Mapping Network
    Transforms normalized multidimensional WSN node features (dim=5)
    into initial oscillator parameters: phase theta_i and frequency omega_i.
    """
    def __init__(self, in_features=5, hidden_dim=64):
        super(FeatureToOscillatorMapping, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 2) # [theta_i, omega_i]

    def forward(self, x):
        """
        x: (batch_size, num_nodes, 5) or (num_nodes, 5)
        Returns:
            z: (batch_size, num_nodes, 2) where z[:, :, 0] is theta (phase), z[:, :, 1] is omega (frequency)
        """
        h = self.relu(self.fc1(x))
        z = self.fc2(h)
        
        # Bound initial phase theta to [0, 2*pi)
        theta = torch.remainder(z[..., 0:1], 2 * np.pi)
        omega = z[..., 1:2]
        
        return torch.cat([theta, omega], dim=-1)
