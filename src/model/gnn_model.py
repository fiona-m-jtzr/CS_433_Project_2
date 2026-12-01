# src/model.py
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class EdgeMessageLayer(MessagePassing):
    """Message passing appliqué indépendamment à chaque pas de temps.
    x : [N, W, H]  (node_dim=0 -> la dimension des nœuds est la première)
    Le message du voisin j est modulé par une porte calculée depuis edge_attr."""

    def __init__(self, hidden, edge_dim, dropout):
        super().__init__(aggr="mean", node_dim=0)
        self.msg = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(edge_dim, hidden)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, edge_index, edge_attr):
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr)   # [N, W, H]
        out = self.update_mlp(torch.cat([x, agg], dim=-1))
        return self.norm(x + out)                                    # residual

    def message(self, x_j, edge_attr):
        # x_j : [E, W, H] ; edge_attr : [E, edge_dim]
        gate = torch.sigmoid(self.gate(edge_attr)).unsqueeze(1)      # [E, 1, H]
        return self.msg(x_j) * gate


class ImputationGNN(nn.Module):
    def __init__(self, hidden=64, layers=3, dropout=0.1,
                 in_dim=9, static_dim=4, edge_dim=7, out_dim=2):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_dim + static_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # bidirectionnel : 2 x (hidden // 2) = hidden en sortie
        self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.gnn = nn.ModuleList(
            [EdgeMessageLayer(hidden, edge_dim, dropout) for _ in range(layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(-1, W, -1)           # [N, W, 4]
        h = self.embed(torch.cat([d.x, static], dim=-1))             # [N, W, H]

        h, _ = self.gru(h)                                           # temporal, per node
        for layer in self.gnn:                                       # spatial, per timestep
            h = layer(h, d.edge_index, d.edge_attr)

        return self.head(h)                                          # [N, W, 2]







class GNN_spatial(torch.nn.Module):
    def __init__(self, hidden=64, layers=3, dropout=0.1, in_dim=9 + 4, out_dim=2):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden, normalize=True, add_self_loops=True)
        self.convs = torch.nn.ModuleList(
            [GCNConv(hidden, hidden, normalize=True, add_self_loops=True)
             for _ in range(layers - 1)])
        self.dropout = dropout
        self.linear = torch.nn.Linear(hidden, out_dim)

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(-1, W, -1)           # [N, W, 4]
        x = torch.cat([d.x, static], dim=-1)                         # [N, W, 13]
        x = x.permute(1, 0, 2).reshape(W * N, -1)                    # W graphs stacked

        offs = torch.arange(W, device=x.device).view(W, 1, 1) * N    # replicate the edges
        ei = (d.edge_index.unsqueeze(0) + offs).permute(1, 0, 2).reshape(2, -1)

        x = F.relu(self.conv1(x, ei))
        for conv in self.convs:
            x = F.dropout(x, self.dropout, self.training)
            x = F.relu(conv(x, ei))

        x = self.linear(x)                                           # [W*N, 2]
        return x.view(W, N, -1).permute(1, 0, 2) 