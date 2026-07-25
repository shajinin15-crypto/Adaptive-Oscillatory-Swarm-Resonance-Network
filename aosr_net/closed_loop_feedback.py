import torch
import torch.nn as nn

class ClosedLoopAdaptiveFeedback(nn.Module):
    """
    Module 4.6: Closed-Loop Adaptive Feedback (CLAF)
    Monitors global synchronization R(t), estimates anomaly severity A(t),
    computes early warning indicator W(t) = 1 - R(t), and adaptively updates coupling strength K(t).
    """
    def __init__(self, eta=0.1, beta=0.5, gamma=0.5, K_min=0.1, K_max=2.0):
        super(ClosedLoopAdaptiveFeedback, self).__init__()
        self.eta = eta
        self.beta = beta
        self.gamma = gamma
        self.K_min = K_min
        self.K_max = K_max
        self.weights = [0.4, 0.3, 0.15, 0.15] # lambda_1 to lambda_4

    def forward(self, R, theta, trust_matrix, features, current_K):
        """
        R: scalar or (batch_size,) global Kuramoto order parameter
        theta: (batch_size, num_nodes)
        trust_matrix: (batch_size, num_nodes, num_nodes)
        features: (batch_size, num_nodes, 5) - [E, L, T, D, F]
        current_K: scalar or (batch_size,)

        Returns:
            updated_K: updated coupling coefficient
            A_t: network anomaly severity index
            W_t: early warning indicator
        """
        is_batched = theta.dim() == 2
        if not is_batched:
            theta = theta.unsqueeze(0)
            features = features.unsqueeze(0)
            if trust_matrix.dim() == 2:
                trust_matrix = trust_matrix.unsqueeze(0)

        # 1. Delta theta_avg: average phase deviation
        phase_std = torch.std(theta, dim=-1) # (B,)

        # 2. Delta T: trust degradation = 1 - mean(trust)
        trust_deg = 1.0 - trust_matrix.mean(dim=(-2, -1)) # (B,)

        # 3. Delta L: traffic imbalance = std(Traffic Load F)
        traffic_imbalance = torch.std(features[..., 4], dim=-1) # (B,)

        # 4. Delta E: energy variation = std(Residual Energy E)
        energy_var = torch.std(features[..., 0], dim=-1) # (B,)

        # Anomaly Severity Index A(t)
        A_t = (self.weights[0] * phase_std +
               self.weights[1] * trust_deg +
               self.weights[2] * traffic_imbalance +
               self.weights[3] * energy_var)

        # Early Warning Indicator W(t) = 1 - R(t)
        W_t = 1.0 - R

        # Adaptive coupling update: K(t+1) = K(t) + eta * [beta * (1 - R) + gamma * A(t)]
        dK = self.eta * (self.beta * W_t + self.gamma * A_t)
        updated_K = torch.clamp(current_K + dK, min=self.K_min, max=self.K_max)

        if not is_batched:
            updated_K = updated_K.squeeze(0)
            A_t = A_t.squeeze(0)
            W_t = W_t.squeeze(0)

        return updated_K, A_t, W_t
