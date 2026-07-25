import torch
import torch.nn as nn
import torch.nn.functional as F

class UnifiedAnomalyDecision(nn.Module):
    """
    Module 4.7: Unified Anomaly Decision
    Formulates latent state vector s_i(t) integrating oscillator synchronization dynamics
    (theta_i, omega_i, local_R, attention alpha_i, trust T_i, early warning W_t)
    along with multidimensional feature indicators, and computes refined posterior probability.
    """
    def __init__(self, in_features=11, hidden_dim=64, num_classes=4, lambda_ref=0.35):
        super(UnifiedAnomalyDecision, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.lambda_ref = lambda_ref

        self.W_d = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, theta, omega, local_R, alpha_ij, trust_matrix, W_t, adj, x=None):
        is_batched = theta.dim() == 2
        if not is_batched:
            theta = theta.unsqueeze(0)
            omega = omega.unsqueeze(0)
            local_R = local_R.unsqueeze(0)
            alpha_ij = alpha_ij.unsqueeze(0)
            if trust_matrix.dim() == 2:
                trust_matrix = trust_matrix.unsqueeze(0)
            if W_t.dim() == 0:
                W_t = W_t.unsqueeze(0)
            if x is not None and x.dim() == 2:
                x = x.unsqueeze(0)

        batch_size, num_nodes = theta.size()

        node_trust = trust_matrix.mean(dim=-1) # (B, N)
        node_alpha = alpha_ij.mean(dim=-1) # (B, N)
        W_t_expand = W_t.unsqueeze(-1).expand(-1, num_nodes) # (B, N)

        if x is not None:
            # Full 11-dimensional state vector: [theta, omega, local_R, node_alpha, node_trust, W_t, E, L, T, D, F]
            s_i = torch.cat([
                torch.stack([theta, omega, local_R, node_alpha, node_trust, W_t_expand], dim=-1),
                x
            ], dim=-1)
        else:
            s_i = torch.stack([theta, omega, local_R, node_alpha, node_trust, W_t_expand], dim=-1)

        h_i = self.W_d(s_i) # (B, N, 64)
        logits = self.classifier(h_i) # (B, N, 4)
        P_i = F.softmax(logits, dim=-1) # (B, N, 4)

        # Spatial Neighborhood Refinement
        neighbor_P = torch.matmul(alpha_ij, P_i)
        P_refined = (1.0 - self.lambda_ref) * P_i + self.lambda_ref * neighbor_P

        if not is_batched:
            P_refined = P_refined.squeeze(0)
            logits = logits.squeeze(0)

        return P_refined, logits
