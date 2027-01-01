import torch
import torch.nn as nn


class SAGEConv(nn.Module):
    """Mean-aggregating GraphSAGE layer with the same parameter names as PyG's SAGEConv."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_l = nn.Linear(in_dim, out_dim)
        self.lin_r = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        source, target = edge_index
        total = torch.zeros_like(x).index_add_(0, target, x[source])
        count = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        count.index_add_(0, target, torch.ones(target.shape[0], dtype=x.dtype, device=x.device))
        return self.lin_l(total / count.clamp(min=1).unsqueeze(1)) + self.lin_r(x)
