# src/model/GNN.py
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


class EdgeMessageLayer(MessagePassing):
    """Message passing applied independently at each time step.
    x : [N, W, H]  (node_dim=0 -> node dimension is the 1st one)
    The message from neighbour j is scaled by a gate computed from edge_attr."""

    def __init__(self, hidden, edge_dim):
        super().__init__(aggr="mean", node_dim=0)
        self.msg = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(edge_dim, hidden)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, edge_index, edge_attr):
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr)   # [N, W, H]
        out = self.update_mlp(torch.cat([x, agg], dim=-1))
        return self.norm(x + out)                                    # residual

    def message(self, x_j, edge_attr):
        gate = torch.sigmoid(self.gate(edge_attr)).unsqueeze(1)      # [E, 1, H]
        return self.msg(x_j) * gate


class GNN(nn.Module):
    """Message passing only, no temporal model: every time step is processed on its own.
    1. Embedding: dynamic and static features -> hidden
    2. GNN: message passing over the grid (separately for each time step)
    3. Head: each node's final state -> P, Q, V
    Information from the substation reaches the meters only through the edges."""

    def __init__(self, hidden=64, layers=3, in_dim=10, static_dim=4, edge_dim=7, out_dim=3):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_dim + static_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.gnn = nn.ModuleList([EdgeMessageLayer(hidden, edge_dim) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(-1, W, -1)           # [N, W, 4]
        h = self.embed(torch.cat([d.x, static], dim=-1))             # [N, W, in_dim + 4] -> [N, W, H]
        for layer in self.gnn:
            h = layer(h, d.edge_index, d.edge_attr)
        return self.head(h)                                          # [N, W, out_dim]