# src/model/GNN.py
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing

IS_SLACK = 2        # column of x_static: [is_bus, is_meter, is_slack, voltage_kV]


class EdgeMessageLayer(MessagePassing):
    """Message passing applied independently at each time step.
    x : [N, W, H]  (node_dim=0 -> node dimension is the 1st one)
    The message from neighbour j is scaled by a gate computed from edge_attr."""

    def __init__(self, hidden, edge_dim, aggr="mean"):
        if aggr not in ("mean", "sum"):
            raise ValueError(f"aggr must be 'mean' or 'sum', not {aggr!r}")
        super().__init__(aggr="add" if aggr == "sum" else "mean", node_dim=0)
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


class SlackInjection(nn.Module):
    """Adds the slack node's state to every node of the same grid:
    h_i <- LayerNorm(h_i + MLP([h_i, source_slack])).
    source: where the slack state is read from (default: h itself)."""

    def __init__(self, hidden):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, slack_idx, batch, source=None):
        src = h if source is None else source
        h_slack = src[slack_idx][batch]                              # own grid's slack, same shape as h
        return self.norm(h + self.mlp(torch.cat([h, h_slack], dim=-1)))


def slack_index(d):
    """Index of the slack node of every grid in the batch, and the grid of every node."""
    slack_idx = (d.x_static[:, IS_SLACK] > 0.5).nonzero().squeeze(1)    # [B]
    batch = getattr(d, "batch", None)
    if batch is None:                                                # single graph, no DataLoader
        batch = torch.zeros(d.x_static.shape[0], dtype=torch.long, device=d.x_static.device)
    if len(slack_idx) != int(batch.max()) + 1:
        raise ValueError("expected exactly one slack node per grid")
    return slack_idx, batch


class GNN(nn.Module):
    """Message passing only, no temporal model: every time step is processed on its own.
    1. Embedding: dynamic and static features -> hidden
    2. GNN: message passing over the grid (separately for each time step)
    3. Head: each node's final state -> P, Q, V

    slack: how the substation information (slack node: P, Q of the whole grid) reaches the nodes
        "none"  : only through the edges (layers hops from the substation)
        "input" : the slack state is injected into every node once, after the embedding
        "every" : injected after the embedding and after every message-passing layer
    aggr: how neighbour messages are combined: "mean" or "sum" (keeps how many there are,
          as power flows add up)
    """

    def __init__(self, hidden=64, layers=3, in_dim=10, static_dim=4, edge_dim=7, out_dim=3,
                 slack="every", aggr="mean"):
        super().__init__()
        if slack not in ("none", "input", "every"):
            raise ValueError(f"slack must be 'none', 'input' or 'every', not {slack!r}")
        self.slack = slack
        self.embed = nn.Sequential(
            nn.Linear(in_dim + static_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.gnn = nn.ModuleList([EdgeMessageLayer(hidden, edge_dim, aggr) for _ in range(layers)])
        n_inject = {"none": 0, "input": 1, "every": layers + 1}[slack]
        self.inject = nn.ModuleList([SlackInjection(hidden) for _ in range(n_inject)])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, d):
        N, W, _ = d.x.shape
        static = d.x_static.unsqueeze(1).expand(-1, W, -1)           # [N, W, 4]
        h = self.embed(torch.cat([d.x, static], dim=-1))             # [N, W, H]

        if self.slack != "none":
            slack_idx, batch = slack_index(d)
            h = self.inject[0](h, slack_idx, batch)

        for i, layer in enumerate(self.gnn):
            h = layer(h, d.edge_index, d.edge_attr)
            if self.slack == "every":
                h = self.inject[i + 1](h, slack_idx, batch)
        return self.head(h)                                          # [N, W, out_dim]