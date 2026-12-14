# src/model/STGNN.py
"""
Spatio-temporal GNN after STGNN-DAE (Kuppannagari et al., e-Energy 2021), which follows
the ST-block design of STGCN (Yu et al., IJCAI 2018):

    ST block = gated temporal convolution -> graph convolution (GCN) -> gated temporal convolution

    gated temporal convolution: Conv1d over time with 2H output channels, then GLU:
        out = A * sigmoid(B),  [A, B] = Conv1d(x)        (learned gate per channel and time step)

Differences to the paper:
    - causal padding over time: the window keeps its length (needed for imputation; the
      paper's convolutions shorten it), and step t only uses steps up to t (no future)
    - residual connections and LayerNorm around each block (as in GNN.py), so several blocks
      can be stacked (layers = number of ST blocks)
    - the masking / denoising is done by the dataset (artificial gaps), as for all models

    x : [N, W, in_dim] = [P, Q, V, visible, calendar...]
    forward(d) -> [N, W, out_dim]
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GraphConv
import torch.nn.functional as F


class GatedTemporalConv(nn.Module):
    """Causal Conv1d over the time axis + GLU, for every node separately. [N, W, H] -> [N, W, H].
    The output at step t only uses steps t - kernel_size + 1 ... t (no future steps)."""

    def __init__(self, hidden, kernel_size=3):
        super().__init__()
        self.pad = kernel_size - 1                     # padding on the left (past) only
        self.conv = nn.Conv1d(hidden, 2 * hidden, kernel_size)
        self.glu = nn.GLU(dim=1)                       # splits the 2H channels into A and B

    def forward(self, h):
        h = F.pad(h.transpose(1, 2), (self.pad, 0))    # [N, H, pad + W]: zeros before the window
        return self.glu(self.conv(h)).transpose(1, 2)  # [N, W, H]


class STBlock(nn.Module):
    """Temporal -> spatial -> temporal, with a residual connection and LayerNorm.
    graph_conv: "gcn" (normalised average, as in the paper) or "sum" (GraphConv, sums
    over the neighbours: keeps how many there are, as power flows add up)."""

    def __init__(self, hidden, kernel_size=3, graph_conv="gcn"):
        super().__init__()
        self.t1 = GatedTemporalConv(hidden, kernel_size)
        if graph_conv == "gcn":
            self.gcn = GCNConv(hidden, hidden)
        elif graph_conv == "sum":
            self.gcn = GraphConv(hidden, hidden, aggr="add")
        else:
            raise ValueError(f"graph_conv must be 'gcn' or 'sum', not {graph_conv!r}")
        self.t2 = GatedTemporalConv(hidden, kernel_size)
        self.norm = nn.LayerNorm(hidden)                     # residual
    def forward(self, h, edge_index):
        z = self.t1(h)                                  # [N, W, H]
        z = self.gcn(z.transpose(0, 1), edge_index)     # [W, N, H]: graph conv on every time step
        z = torch.relu(z).transpose(0, 1)               # back to [N, W, H]
        z = self.t2(z)
        return self.norm(h + z)                         # residual


class STGNN(nn.Module):
    """1. Embedding: dynamic and static features -> hidden
    2. ST blocks (layers of them): gated temporal conv -> GCN -> gated temporal conv
    3. Head: hidden -> P, Q, V
    edge_dim is accepted for the common interface; plain GCN does not use edge features."""

    def __init__(self, hidden=64, layers=2, in_dim=10, static_dim=4, edge_dim=7, out_dim=3,
                 kernel_size=3, graph_conv="gcn"):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_dim + static_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.blocks = nn.ModuleList([STBlock(hidden, kernel_size, graph_conv) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(-1, W, -1)          # [N, W, static_dim]
        h = self.embed(torch.cat([d.x, static], dim=-1))            # [N, W, H]
        for block in self.blocks:
            h = block(h, d.edge_index)
        return self.head(h)                                          # [N, W, out_dim]
