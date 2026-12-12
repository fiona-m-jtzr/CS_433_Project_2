# src/model/GRIN_lite.py
"""
GRIN built from the two simple models: the GRU cell of GRU.py and the edge-gated
message passing of GNN.py (same layers, same slack injection).

It keeps GRIN's order of operations per time step (Cini et al., ICLR 2022), one direction:
    1. first stage    y1 = first_stage(h)                      from the node's own past
    2. fill           x1 = where(visible, x, y1)
    3. spatial dec.   z  = dec_in([x1, visible, u, h])
                      s  = neighbours(z)                       first hop: neighbours only
                      s  = EdgeMessageLayer(s)  x (layers - 1) further hops
                      (+ slack injection, see below)
                      y2 = read_out([s, h])
    4. fill           x2 = where(visible, x, y2)
    5. update         h  = GRUCell([x2, visible, u], h)

layers: hops of the spatial decoder per time step (1 = GRIN's decoder_order 1).
slack : how the substation information reaches the nodes in the decoder (as in GNN.py)
    "none"  : only through the edges
    "input" : the slack's own decoder input z (its P, Q and memory) is injected into
              every node once, after the first hop
    "every" : as "input", and the slack's current state again after every further hop
              (with layers=1, "every" is the same as "input")

Difference to full GRIN: the GRU gates are ordinary linear layers (nn.GRUCell)
instead of message passing; space enters through the spatial decoder only.

    x : [N, W, in_dim] = [P, Q, V, visible, calendar...]
    forward(d)                  -> imputation [N, W, out_dim]
    forward(d, return_all=True) -> (imputation, first-stage predictions)
"""
import torch
import torch.nn as nn

from src.model.GNN import EdgeMessageLayer, SlackInjection, slack_index, IS_SLACK


class GRINLite(nn.Module):
    def __init__(self, hidden=64, layers=1, in_dim=10, static_dim=4, edge_dim=7, out_dim=3,
                 slack="every", aggr="mean"):
        super().__init__()
        if slack not in ("none", "input", "every"):
            raise ValueError(f"slack must be 'none', 'input' or 'every', not {slack!r}")
        if layers < 1:
            raise ValueError("layers (decoder hops) must be >= 1")
        self.out_dim, self.hidden, self.slack = out_dim, hidden, slack
        u_dim = (in_dim - out_dim - 1) + static_dim          # calendar + static features
        cell_in = 2 * out_dim + u_dim                        # [values, mask, u]

        self.cell = nn.GRUCell(cell_in, hidden)              # temporal part (as in GRU.py, one step)
        self.first_stage = nn.Linear(hidden, out_dim)
        self.dec_in = nn.Linear(cell_in + hidden, hidden)    # [x1, mask, u, h] -> hidden
        self.mp = EdgeMessageLayer(hidden, edge_dim, aggr)           # first hop (neighbours only)
        self.mp_more = nn.ModuleList([EdgeMessageLayer(hidden, edge_dim, aggr) for _ in range(layers - 1)])
        n_inject = {"none": 0, "input": 1, "every": layers}[slack]
        self.inject = nn.ModuleList([SlackInjection(hidden) for _ in range(n_inject)])
        self.read_out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                      nn.Linear(hidden, out_dim))

    def neighbours(self, z, edge_index, edge_attr):
        """Edge-gated mean over the NEIGHBOURS only (no self, as GRIN's decoder).
        EdgeMessageLayer works on [N, W, H]; one time step is passed as W = 1."""
        return self.mp.propagate(edge_index, x=z.unsqueeze(1), edge_attr=edge_attr).squeeze(1)

    def decode(self, z, d, slack_idx, batch):
        """Spatial decoder for one time step: z [N, H] -> s [N, H]."""
        s = self.neighbours(z, d.edge_index, d.edge_attr)             # first hop, neighbours only
        if self.slack != "none":                                      # slack's own input + memory
            s = self.inject[0](s, slack_idx, batch, source=z)
        s = s.unsqueeze(1)                                            # [N, 1, H] for the layers
        for i, layer in enumerate(self.mp_more):                      # further hops
            s = layer(s, d.edge_index, d.edge_attr)
            if self.slack == "every":
                s = self.inject[i + 1](s, slack_idx, batch)
        return s.squeeze(1)

    def forward(self, d, return_all=False):
        C, (N, W, _) = self.out_dim, d.x.shape
        x = d.x[..., :C]
        mask = (d.x[..., C:C + 1] > 0.5).expand(-1, -1, C).clone()   # one flag for P, Q, V
        mask[d.x_static[:, IS_SLACK] > 0, :, 2:] = False             # slack: only P, Q measured
        u = torch.cat([d.x[..., C + 1:], d.x_static.unsqueeze(1).expand(-1, W, -1)], dim=-1)
        slack_idx, batch = slack_index(d) if self.slack != "none" else (None, None)

        h = x.new_zeros(N, self.hidden)
        imputations, predictions = [], []
        for t in range(W):
            x_t, m_t, u_t = x[:, t], mask[:, t], u[:, t]
            m_f = m_t.float()
            y1 = self.first_stage(h)                                  # 1. from the past
            x1 = torch.where(m_t, x_t, y1)                            # 2.
            z = self.dec_in(torch.cat([x1, m_f, u_t, h], dim=-1))
            s = self.decode(z, d, slack_idx, batch)                   # 3. spatial decoder
            y2 = self.read_out(torch.cat([s, h], dim=-1))
            x2 = torch.where(m_t, x_t, y2)                            # 4.
            h = self.cell(torch.cat([x2, m_f, u_t], dim=-1), h)       # 5. memory update
            imputations.append(y2)
            predictions.append(y1)
        imp, pred = torch.stack(imputations, dim=1), torch.stack(predictions, dim=1)
        return (imp, pred) if return_all else imp