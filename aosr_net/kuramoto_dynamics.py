import torch
import torch.nn as nn
import numpy as np

class AdaptiveKuramotoDynamics(nn.Module):
    """
    Module 4.4: Adaptive Kuramoto Oscillator Dynamics
    Simulates continuous-time oscillator phase synchronization using
    Forward Euler numerical integration (dt = 0.01).
    """
    def __init__(self, alpha=0.05, dt=0.01, lambda_trust=0.9):
        super(AdaptiveKuramotoDynamics, self).__init__()
        self.alpha = alpha
        self.dt = dt
        self.lambda_trust = lambda_trust

    def forward(self, theta, omega, adj, trust_matrix, K):
        """
        theta: (batch_size, num_nodes) or (num_nodes,)
        omega: (batch_size, num_nodes) or (num_nodes,)
        adj: (num_nodes, num_nodes)
        trust_matrix: (batch_size, num_nodes, num_nodes)
        K: (batch_size,) or scalar
        """
        is_batched = theta.dim() == 2
        if not is_batched:
            theta = theta.unsqueeze(0)
            omega = omega.unsqueeze(0)

        batch_size, num_nodes = theta.size()
        device = theta.device

        if not isinstance(K, torch.Tensor):
            K = torch.tensor(K, device=device)
        if K.dim() == 0:
            K = K.unsqueeze(0).expand(batch_size)
        elif K.dim() == 1 and K.size(0) != batch_size:
            K = K[0].unsqueeze(0).expand(batch_size)

        # Compute phase difference matrix: theta_j - theta_i
        theta_i = theta.unsqueeze(2) # (B, N, 1)
        theta_j = theta.unsqueeze(1) # (B, 1, N)
        phase_diff = theta_j - theta_i # (B, N, N)

        # Behavioral consistency score S_ij
        S_ij = torch.exp(- (phase_diff ** 2) / 0.5)

        if trust_matrix.dim() == 2:
            trust_matrix_b = trust_matrix.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            trust_matrix_b = trust_matrix
        
        trust_next = self.lambda_trust * trust_matrix_b + (1.0 - self.lambda_trust) * S_ij

        # Coupling force with sinusoidal phase-lag interaction
        adj_b = adj.unsqueeze(0).expand(batch_size, -1, -1)
        effective_coupling = adj_b * trust_next * torch.sin(phase_diff - self.alpha)

        deg = adj.sum(dim=-1).clamp(min=1.0) # (N,)
        interaction_sum = effective_coupling.sum(dim=-1) # (B, N)
        
        # Coupling multiplier: (B, 1) / (1, N) -> (B, N)
        coupling_term = (K.unsqueeze(-1) / deg.unsqueeze(0)) * interaction_sum
        
        dtheta_dt = omega + coupling_term
        
        # Forward Euler integration step
        theta_next = theta + self.dt * dtheta_dt
        theta_next = torch.remainder(theta_next, 2 * np.pi)

        # Calculate Global Kuramoto Order Parameter R(t) = |1/N * sum e^(j * theta_i)|
        complex_phasor = torch.complex(torch.cos(theta_next), torch.sin(theta_next))
        global_R = torch.abs(complex_phasor.mean(dim=-1)) # (B,)

        # Calculate Local Order Parameter R_i(t)
        complex_phasor_j = complex_phasor.unsqueeze(1) # (B, 1, N)
        local_sum = (adj_b * complex_phasor_j).sum(dim=-1) # (B, N)
        local_R = torch.abs(local_sum / deg.unsqueeze(0)) # (B, N)

        if not is_batched:
            theta_next = theta_next.squeeze(0)
            trust_next = trust_next.squeeze(0)
            global_R = global_R.squeeze(0)
            local_R = local_R.squeeze(0)

        return theta_next, trust_next, global_R, local_R
