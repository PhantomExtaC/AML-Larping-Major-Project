import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.services.graph_models.sage_layers import SAGEConv


class Encoder(nn.Module):
    def __init__(self, node_dim: int, hidden: int, out: int):
        super().__init__()
        self.conv1, self.norm1 = SAGEConv(node_dim, hidden), nn.LayerNorm(hidden)
        self.conv2, self.norm2 = SAGEConv(hidden, out), nn.LayerNorm(out)

    def forward(self, x, edge_index):
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        return self.norm2(self.conv2(x, edge_index))


class Classifier(nn.Module):
    def __init__(self, embedding: int, edge_dim: int, hidden: int, second: int):
        super().__init__()
        # Dropout layers keep the same positions as in training, so weight names match.
        self.network = nn.Sequential(
            nn.Linear(embedding * 4 + edge_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(hidden, second), nn.ReLU(), nn.Dropout(0.25), nn.Linear(second, 1))

    def forward(self, z, edges, attr):
        s, d = z[edges[0]], z[edges[1]]
        return self.network(torch.cat([s, d, (s - d).abs(), s * d, attr], dim=1)).squeeze(-1)


class GraphSAGEEdgeV1(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden_dim, embedding_dim, classifier_dims):
        super().__init__()
        self.encoder = Encoder(node_dim, hidden_dim, embedding_dim)
        self.classifier = Classifier(embedding_dim, edge_dim, *classifier_dims)

    def forward(self, x, edge_index, targets, target_attr):
        return self.classifier(self.encoder(x, edge_index), targets, target_attr)
