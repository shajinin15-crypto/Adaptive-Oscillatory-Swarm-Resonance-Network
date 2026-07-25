import torch
import torch.nn as nn

class ResonanceAttentionMechanism(nn.Module):
    """
    Module 4.5: Resonance Attention Mechanism (RAM)
    Dynamically computes attention weights based on phase coherence and adaptive trust.
    Phase coherence C_ij = exp(-|theta_i - theta_j|^2 / tau), tau = 0.5.
    Resonance attention coefficient alpha_ij = (C_ij * T_ij) / sum_k (C_ik * T_ik).
    """
    def __init__(self, tau=0.5):
        super(ResonanceAttentionMechanism, self).__init__()
        self.tau = tau

    def forward(self, theta, z, adj, trust_matrix):
        """
        theta: (batch_size, num_nodes) or (num_nodes,)
        z: (batch_size, num_nodes, 2) or (num_nodes, 2) - [theta, omega]
        adj: (num_nodes, num_nodes)
        trust_matrix: (batch_size, num_nodes, num_nodes) or (num_nodes, num_nodes)

        Returns:
            alpha_ij: (batch_size, num_nodes, num_nodes) normalized attention weights
            r_i: (batch_size, num_nodes, 2) aggregated neighborhood representation
        """
        is_batched = theta.dim() == 2
        if not is_batched:
            theta = theta.unsqueeze(0)
            z = z.unsqueeze(0)
            if trust_matrix.dim() == 2:
                trust_matrix = trust_matrix.unsqueeze(0)

        batch_size, num_nodes = theta.size()
        adj_b = adj.unsqueeze(0).expand(batch_size, -1, -1)

        # Compute Phase Coherence C_ij(t)
        theta_i = theta.unsqueeze(2)
        theta_j = theta.unsqueeze(1)
        C_ij = torch.exp(- ((theta_i - theta_j) ** 2) / self.tau)

        # Unnormalized attention score: C_ij * T_ij masked by adj
        unnorm_attn = C_ij * trust_matrix * adj_b

        # Softmax / L1 Normalization over neighborhood neighbors
        denom = unnorm_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        alpha_ij = unnorm_attn / denom

        # Aggregated neighborhood state r_i(t) = sum_j alpha_ij * z_j
        # z: (B, N, 2) -> z_j: (B, 1, N, 2)
        # alpha_ij: (B, N, N) -> alpha_ij: (B, N, N, 1)
        r_i = torch.matmul(alpha_ij, z)

        if not is_batched:
            alpha_ij = alpha_ij.squeeze(0)
            r_i = r_i.squeeze(0)

        return alpha_ij, r_i
