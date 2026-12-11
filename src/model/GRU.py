# src/model/GRU.py
import torch
import torch.nn as nn


class GRU(nn.Module):
    """1. Embedding: dynamic and static features -> hidden
    2. GRU over the time steps of each node (unidirectional)
    3. Head: hidden -> P, Q, V"""

    def __init__(self, hidden=64, layers=1, in_dim=10, static_dim=4, edge_dim=7, out_dim=3,
                 bidirectional=False, dropout=0.0):
        super().__init__()                     
        self.embed = nn.Sequential(
            nn.Linear(in_dim + static_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # bidirectional: two directions of hidden // 2 each, so the output stays `hidden` wide
        self.gru = nn.GRU(hidden, hidden // 2 if bidirectional else hidden,
                          num_layers=layers, batch_first=True, bidirectional=bidirectional,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(-1, W, -1)          # [N, W, static_dim]
        h = self.embed(torch.cat([d.x, static], dim=-1))            # [N, W, hidden]
        h, _ = self.gru(h)                                          # [N, W, hidden], per node over time
        return self.head(h)                                         # [N, W, out_dim]