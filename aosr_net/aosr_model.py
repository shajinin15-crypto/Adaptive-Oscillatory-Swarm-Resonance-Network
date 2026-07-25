import torch
import torch.nn as nn
from .feature_mapping import FeatureToOscillatorMapping
from .kuramoto_dynamics import AdaptiveKuramotoDynamics
from .resonance_attention import ResonanceAttentionMechanism
from .closed_loop_feedback import ClosedLoopAdaptiveFeedback
from .anomaly_decision import UnifiedAnomalyDecision
from .proactive_resilience import ProactiveNetworkResilience

class AOSRNet(nn.Module):
    """
    Complete End-to-End AOSR-Net (Adaptive Oscillatory Swarm Resonance Network) Architecture
    as specified in the manuscript.
    """
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4, sim_steps=5):
        super(AOSRNet, self).__init__()
        self.sim_steps = sim_steps
        
        # 1. Feature-to-Oscillator Mapping
        self.feature_mapping = FeatureToOscillatorMapping(in_features=in_features, hidden_dim=hidden_dim)
        
        # 2. Adaptive Kuramoto Oscillator Dynamics
        self.kuramoto_dynamics = AdaptiveKuramotoDynamics(alpha=0.05, dt=0.01, lambda_trust=0.9)
        
        # 3. Resonance Attention Mechanism
        self.resonance_attention = ResonanceAttentionMechanism(tau=0.5)
        
        # 4. Closed-Loop Adaptive Feedback
        self.closed_loop_feedback = ClosedLoopAdaptiveFeedback(eta=0.1, beta=0.5, gamma=0.5)
        
        # 5. Unified Anomaly Decision
        self.anomaly_decision = UnifiedAnomalyDecision(in_features=11, hidden_dim=hidden_dim, num_classes=num_classes)
        
        # 6. Proactive Network Resilience
        self.proactive_resilience = ProactiveNetworkResilience()

    def forward(self, x, adj, initial_trust=None, K_init=1.0):
        is_batched = x.dim() == 3
        if not is_batched:
            x = x.unsqueeze(0)
        
        batch_size, num_nodes, _ = x.size()
        device = x.device

        if initial_trust is None:
            trust_matrix = torch.ones((batch_size, num_nodes, num_nodes), device=device)
        else:
            trust_matrix = initial_trust if initial_trust.dim() == 3 else initial_trust.unsqueeze(0)

        # 1. Feature-to-Oscillator Mapping: x -> z = [theta, omega]
        z = self.feature_mapping(x)
        theta = z[..., 0]
        omega = z[..., 1]

        K = torch.tensor(K_init, device=device).expand(batch_size)

        # 2. Kuramoto Dynamics multi-step simulation
        for s in range(self.sim_steps):
            theta, trust_matrix, global_R, local_R = self.kuramoto_dynamics(
                theta, omega, adj, trust_matrix, K
            )

        # 3. Resonance Attention Mechanism
        z_curr = torch.stack([theta, omega], dim=-1)
        alpha_ij, r_i = self.resonance_attention(theta, z_curr, adj, trust_matrix)

        # 4. Closed-Loop Adaptive Feedback
        K_updated, A_t, W_t = self.closed_loop_feedback(global_R, theta, trust_matrix, x, K)

        # 5. Unified Anomaly Decision
        P_refined, logits = self.anomaly_decision(
            theta, omega, local_R, alpha_ij, trust_matrix, W_t, adj, x=x
        )

        pred_labels = torch.argmax(P_refined, dim=-1)

        # 6. Proactive Network Resilience
        adj_resilient, features_resilient, nri = self.proactive_resilience(
            pred_labels, adj, x, trust_matrix, global_R
        )

        if not is_batched:
            P_refined = P_refined.squeeze(0)
            logits = logits.squeeze(0)
            pred_labels = pred_labels.squeeze(0)

        return {
            'probabilities': P_refined,
            'logits': logits,
            'predictions': pred_labels,
            'global_R': global_R,
            'anomaly_severity': A_t,
            'early_warning': W_t,
            'nri': nri,
            'coupling_K': K_updated,
            'trust_matrix': trust_matrix,
            'resilient_adj': adj_resilient,
            'resilient_features': features_resilient
        }
