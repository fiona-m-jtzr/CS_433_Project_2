# src/model.py
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter


class EdgeMessageLayer(MessagePassing):
    """Message passing applied independtly at each time step.
    x : [N, W, H]  (node_dim=0 -> node dimension is the 1st one)
    Message from neighbor j is modulated by an operation computed from edge_attr."""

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
    """
    4 operations: 
    1.Embedding: transformation of dynamic and static (no time evolution) information into a hidden dimension embedding
    2.GRU: Learning time dependencies
    3.GNN: Gathers information from neighbors with message passing.
    4.Head: output prediction of dimension 3 (p, q and v values)
    """
    def __init__(self, hidden=64, layers=3, dropout=0.1,
                 in_dim=10, static_dim=4, edge_dim=7, out_dim=3):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_dim + static_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # bidirectionnel : 2 x (hidden // 2) = hidden en sortie
        self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)    # Bidirectional means it handles
                                                                                        # time in both directions. 
                                                                                        # We can very likely change that! 
        self.gnn = nn.ModuleList(
            [EdgeMessageLayer(hidden, edge_dim, dropout) for _ in range(layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),   # [node, grid mean, slack] = 3 * hidden
            nn.Linear(hidden, out_dim),
        )

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(-1, W, -1)           # Copies static variables to dimension [N, W, 4]
        h = self.embed(torch.cat([d.x, static], dim=-1))             # Embbeds dynamic and static varaibles : [N, W, 14] -> [N, W, H]

        h, _ = self.gru(h)                                           # Learns temporal dependencies, per node
                                                                     # For instance, a node value can depend on tk-1, tk-2, etc. 
        batch = getattr(d, "batch", None)
        if batch is None:
            batch = torch.zeros(N, dtype=torch.long, device=h.device)

        for layer in self.gnn:
            h = layer(h, d.edge_index, d.edge_attr)
        grid = scatter(h, batch, dim=0, reduce="mean")[batch]   # [N, W, H]: grid average per step
        is_slack = d.x_static[:, 2] > 0                                  # one slack node per grid
        B = int(batch.max()) + 1
        slack = h.new_zeros(B, W, h.size(-1))
        slack[batch[is_slack]] = h[is_slack]                           # [B, W, H]: busbar state per grid
        return self.head(torch.cat([h, grid, slack[batch]], dim=-1))   # head input: 3 * hidden
