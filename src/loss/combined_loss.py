# src/losses/combined_loss.py
"""
Training loss: data loss + lambda * power balance + lambda_V * voltage drop.
Data loss from src/losses/masked_mae.py, physics terms from src/physics/physics_loss.py.
"""
import torch

from src.losses.masked_mae import masked_mae
from src.physics.physics_loss import physics_loss, voltage_loss


def combined_loss(pred, d, consts, y_scale, y_shift, penalty, penalty_V):
    """
    Mayeul 01/12/2026: computes the masked MAE and adds Sondre's physical loss.

    data loss (masked MAE, normalised) + penalty * power balance loss + penalty_V * voltage drop loss.
    pred, d.y: [N, W, 3] normalised. consts: from build_constants (physics_loss.py).
    Returns total, data, physics, voltage drop loss.
    """
    data = masked_mae(pred, d.y, d.target_mask)
    if penalty == 0 and penalty_V == 0:
        return data, data, torch.zeros_like(data), torch.zeros_like(data)

    B = d.num_graphs
    slack = d.slack_pq.view(B, -1, 2)                              # [B, W, 2] physical
    phys, volt = 0.0, 0.0
    for b in range(B):
        c = consts[int(d.grid[b])]
        idx = d.ptr[b] + c["ln"]                                   # load nodes, in column order of y
        p = (pred[idx] * y_scale + y_shift).transpose(0, 1)       # [W, L, 3] kW / kvar / p.u.
        t = (d.y[idx] * y_scale + y_shift).transpose(0, 1)
        hid = d.target_mask[idx].T                                 # [W, L] hidden on purpose
        full = torch.where(hid.unsqueeze(-1), p, t)                # prediction where hidden, else stored value
        n_hidden = hid.sum(-1)                                     # [W]
        P_full, Q_full, V_full = full.unbind(-1)                   # each [W, L]: kW / kvar / p.u.
        phys = phys + physics_loss(P_full, Q_full, V_full, slack[b, :, 0], slack[b, :, 1],
                                   c["D"], c["R"], c["X"], c["V"], c["Qc"],
                                   n_hidden, y_scale[0], y_scale[1])
        volt = volt + voltage_loss(P_full, Q_full, V_full, c["D"], c["R"], c["X"], c["V"],
                                   V_scale=y_scale[2], hidden=hid)

    phys = phys / B
    volt = volt / B
    return data + penalty * phys + penalty_V * volt, data, phys, volt