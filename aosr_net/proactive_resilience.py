import torch
import torch.nn as nn

class ProactiveNetworkResilience(nn.Module):
    """
    Module 4.8: Proactive Network Resilience (PNR)
    Executes automated recovery actions:
    1. Malicious Node Isolation (link disconnect).
    2. Sensor Outlier Data Correction (neighborhood averaging).
    3. Communication Hotspot Load Redistribution (traffic balancing).
    4. Calculates Network Resilience Index (NRI).
    """
    def __init__(self, omega1=0.5, omega2=0.3, omega3=0.2, mu=0.3):
        super(ProactiveNetworkResilience, self).__init__()
        self.omega1 = omega1
        self.omega2 = omega2
        self.omega3 = omega3
        self.mu = mu

    def forward(self, pred_labels, adj, features, trust_matrix, global_R):
        """
        pred_labels: (batch_size, num_nodes) predicted class indices 0:Normal, 1:Outlier, 2:Hotspot, 3:Malicious
        adj: (num_nodes, num_nodes)
        features: (batch_size, num_nodes, 5) - [E, L, T, D, F]
        trust_matrix: (batch_size, num_nodes, num_nodes)
        global_R: (batch_size,) or scalar

        Returns:
            updated_adj: (batch_size, num_nodes, num_nodes)
            corrected_features: (batch_size, num_nodes, 5)
            nri: (batch_size,) Network Resilience Index
        """
        is_batched = pred_labels.dim() == 2
        if not is_batched:
            pred_labels = pred_labels.unsqueeze(0)
            features = features.unsqueeze(0)
            if trust_matrix.dim() == 2:
                trust_matrix = trust_matrix.unsqueeze(0)
            if global_R.dim() == 0:
                global_R = global_R.unsqueeze(0)

        batch_size, num_nodes = pred_labels.size()
        adj_b = adj.unsqueeze(0).expand(batch_size, -1, -1).clone()
        corrected_features = features.clone()

        # 1. Malicious Node Link Isolation (Class 3)
        malicious_mask = (pred_labels == 3) # (B, N)
        for b in range(batch_size):
            m_nodes = torch.where(malicious_mask[b])[0]
            if len(m_nodes) > 0:
                adj_b[b, m_nodes, :] = 0.0
                adj_b[b, :, m_nodes] = 0.0

        # 2. Sensor Outlier Data Correction (Class 1)
        outlier_mask = (pred_labels == 1) # (B, N)
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        # Neighbor average features
        neighbor_avg_feat = torch.matmul(adj.unsqueeze(0), features) / deg.unsqueeze(0) # (B, N, 5)
        
        for b in range(batch_size):
            o_nodes = torch.where(outlier_mask[b])[0]
            if len(o_nodes) > 0:
                corrected_features[b, o_nodes, :] = neighbor_avg_feat[b, o_nodes, :]

        # 3. Communication Hotspot Traffic Load Redistribution (Class 2)
        hotspot_mask = (pred_labels == 2) # (B, N)
        avg_traffic = features[..., 4].mean(dim=-1, keepdim=True) # (B, 1)
        for b in range(batch_size):
            h_nodes = torch.where(hotspot_mask[b])[0]
            if len(h_nodes) > 0:
                # Reduce outgoing load F_i^*(t) = F_i(t) - mu * (F_i(t) - F_bar)
                curr_F = corrected_features[b, h_nodes, 4]
                new_F = curr_F - self.mu * (curr_F - avg_traffic[b])
                corrected_features[b, h_nodes, 4] = torch.clamp(new_F, 0.0, 1.0)

        # 4. Calculate Network Resilience Index NRI(t) = w1 * R(t) + w2 * T_bar(t) + w3 * E_bar(t)
        mean_trust = trust_matrix.mean(dim=(-2, -1)) # (B,)
        mean_energy = corrected_features[..., 0].mean(dim=-1) # (B,)

        nri = self.omega1 * global_R + self.omega2 * mean_trust + self.omega3 * mean_energy

        if not is_batched:
            adj_b = adj_b.squeeze(0)
            corrected_features = corrected_features.squeeze(0)
            nri = nri.squeeze(0)

        return adj_b, corrected_features, nri
