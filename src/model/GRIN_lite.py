# src/model/GRIN_lite.py
"""
GRIN built from the two simple models: the GRU cell of GRU.py and the edge-gated
message passing of GNN.py.

It keeps GRIN's order of operations per time step (Cini et al., ICLR 2022), one direction:
    1. first stage    y1 = first_stage(h)                      from the node's own past
    2. fill           x1 = where(visible, x, y1)
    3. spatial dec.   y2 = read_out([neighbours(x1, visible, u, h), h])   neighbours only
    4. fill           x2 = where(visible, x, y2)
    5. update         h  = GRUCell([x2, visible, u], h)

Difference to full GRIN (GRIN.py): the GRU gates are ordinary linear layers (nn.GRUCell)
instead of message passing. Space enters once per time step, through the spatial decoder,
and reaches the memory through the filled input x2. One message passing per step instead
of three gates x K hops: much faster, but information moves only one hop per time step.

    x : [N, W, in_dim] = [P, Q, V, visible, calendar...]
    forward(d)                  -> imputation [N, W, out_dim]
    forward(d, return_all=True) -> (imputation, first-stage predictions)
"""
import torch
import torch.nn as nn

from src.model.GNN import EdgeMessageLayer


class GRINLite(nn.Module):
    def __init__(self, hidden=64, layers=1, in_dim=10, static_dim=4, edge_dim=7, out_dim=3):
        super().__init__()                       # layers: accepted for the common interface, not used
        self.out_dim, self.hidden = out_dim, hidden
        u_dim = (in_dim - out_dim - 1) + static_dim          # calendar + static features
        cell_in = 2 * out_dim + u_dim                        # [values, mask, u]

        self.cell = nn.GRUCell(cell_in, hidden)              # temporal part (as in GRU.py, one step)
        self.first_stage = nn.Linear(hidden, out_dim)
        self.dec_in = nn.Linear(cell_in + hidden, hidden)    # [x1, mask, u, h] -> hidden
        self.mp = EdgeMessageLayer(hidden, edge_dim)         # hop 1: neighbours only
        self.mp_more = nn.ModuleList(                        # hops 2..layers: full layers
            [EdgeMessageLayer(hidden, edge_dim) for _ in range(layers - 1)])
        self.read_out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                      nn.Linear(hidden, out_dim))

    def neighbours(self, z, edge_index, edge_attr):
        """Hop 1: edge-gated mean over the NEIGHBOURS only (as GRIN's decoder).
        Hops 2..layers: full EdgeMessageLayers (with residual), so information
        from further away arrives at the same time step."""
        s = self.mp.propagate(edge_index, x=z.unsqueeze(1), edge_attr=edge_attr)   # [N, 1, H]
        for layer in self.mp_more:
            s = layer(s, edge_index, edge_attr)
        return s.squeeze(1)

    def forward(self, d, return_all=False):
        C, (N, W, _) = self.out_dim, d.x.shape
        x = d.x[..., :C]
        mask = (d.x[..., C:C + 1] > 0.5).expand(-1, -1, C).clone()   # one flag for P, Q, V
        mask[d.x_static[:, 2] > 0, :, 2:] = False                    # slack: only P, Q measured
        u = torch.cat([d.x[..., C + 1:], d.x_static.unsqueeze(1).expand(-1, W, -1)], dim=-1)

        h = x.new_zeros(N, self.hidden)
        imputations, predictions = [], []
        for t in range(W):
            x_t, m_t, u_t = x[:, t], mask[:, t], u[:, t]
            m_f = m_t.float()
            y1 = self.first_stage(h)                                  # 1. from the past
            x1 = torch.where(m_t, x_t, y1)                            # 2.
            z = self.dec_in(torch.cat([x1, m_f, u_t, h], dim=-1))
            s = self.neighbours(z, d.edge_index, d.edge_attr)         # 3. neighbours only
            y2 = self.read_out(torch.cat([s, h], dim=-1))
            x2 = torch.where(m_t, x_t, y2)                            # 4.
            h = self.cell(torch.cat([x2, m_f, u_t], dim=-1), h)       # 5. memory update
            imputations.append(y2)
            predictions.append(y1)
        imp, pred = torch.stack(imputations, dim=1), torch.stack(predictions, dim=1)
        return (imp, pred) if return_all else imp