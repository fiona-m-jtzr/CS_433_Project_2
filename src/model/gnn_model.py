import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import scatter


class EncoderGCNDecoder(nn.Module):
    """Time first (GRU per node), then space (GCN on a per-node summary),
    then combine both for every time step."""
    def __init__(self, in_dyn=9, in_static=4, hidden=64):
        super().__init__()
        self.enc = nn.GRU(in_dyn + in_static, hidden, batch_first=True, bidirectional=True)
        H = 2 * hidden                                   # forward + backward
        self.gcn1 = GCNConv(H, H)
        self.gcn2 = GCNConv(H, H)
        self.dec = nn.Linear(3 * H, 2) 

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(N, W, -1)
        steps, _ = self.enc(torch.cat([d.x, static], -1))     # [N, W, H]: one state per step
        summary = steps.mean(dim=1)                           # [N, H]: one vector per node
        ctx = self.gcn1(summary, d.edge_index).relu()         # mix with neighbours
        ctx = self.gcn2(ctx, d.edge_index).relu()
        ctx = ctx.unsqueeze(1).expand(N, W, -1)               # back to every time step
        # whole grid, per time step: mean over all nodes of the same grid
        grid = scatter(steps, d.batch, dim=0, reduce="mean")   # [8, 672, 128]: one per grid
        grid = grid[d.batch]                                   # [679, 672, 128]: back to each node
        return self.dec(torch.cat([steps, ctx, grid], -1))
