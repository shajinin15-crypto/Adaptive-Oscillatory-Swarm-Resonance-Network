import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiFusionNet(nn.Module):
    """MultiFusionNet baseline: Spatiotemporal graph learning with spatial/temporal attention."""
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4):
        super(MultiFusionNet, self).__init__()
        self.conv1 = nn.Linear(in_features, hidden_dim)
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        # x: (B, N, 5)
        # Graph Message Passing
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        norm_adj = adj / deg
        h_graph = torch.matmul(norm_adj.unsqueeze(0), x)
        h = F.relu(self.conv1(h_graph))
        attn_w = F.softmax(self.attn(h), dim=-1)
        h_fused = h * attn_w
        logits = self.classifier(h_fused)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


class TrustAwareGNN(nn.Module):
    """TrustAware-GNN baseline: GNN integrating contextual trust into graph message propagation."""
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4):
        super(TrustAwareGNN, self).__init__()
        self.fc_trust = nn.Linear(in_features, hidden_dim)
        self.gc1 = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        h = F.relu(self.fc_trust(x))
        # Trust-weighted adjacency
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        norm_adj = adj / deg
        h_aggr = torch.matmul(norm_adj.unsqueeze(0), h)
        h_out = F.relu(self.gc1(h_aggr))
        logits = self.classifier(h_out)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


class EPSTM(nn.Module):
    """EPSTM baseline: Evolutionary trust-driven optimization model."""
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4):
        super(EPSTM, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        h = F.relu(self.fc1(x))
        logits = self.fc2(h)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


class BiLSTMTrust(nn.Module):
    """BiLSTM-Trust baseline: Recurrent neural network for temporal trust modeling."""
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4):
        super(BiLSTMTrust, self).__init__()
        self.bilstm = nn.LSTM(in_features, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        # x: (B, N, 5)
        out, _ = self.bilstm(x)
        logits = self.classifier(out)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


class GADTrans(nn.Module):
    """GADTrans baseline: Graph Transformer for dynamic graph anomaly detection."""
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4, nhead=4):
        super(GADTrans, self).__init__()
        self.proj = nn.Linear(in_features, hidden_dim)
        self.transformer_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        h = self.proj(x)
        h_trans = self.transformer_layer(h)
        logits = self.classifier(h_trans)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


class DGNNTF(nn.Module):
    """DGNN-TF baseline: Dynamic graph neural network with time-frequency fusion."""
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4):
        super(DGNNTF, self).__init__()
        self.fc = nn.Linear(in_features, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        h = F.relu(self.fc(x))
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        norm_adj = adj / deg
        h_aggr = torch.matmul(norm_adj.unsqueeze(0), h)
        logits = self.fc_out(h_aggr)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


class DynamicKnowledgeGraph(nn.Module):
    """Dynamic Knowledge Graph baseline: Context-aware graph framework."""
    def __init__(self, in_features=5, hidden_dim=64, num_classes=4):
        super(DynamicKnowledgeGraph, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        h = F.gelu(self.fc1(x))
        logits = self.fc2(h)
        probs = F.softmax(logits, dim=-1)
        return logits, probs
