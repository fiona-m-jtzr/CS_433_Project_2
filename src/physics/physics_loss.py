import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx

METER_EDGE = 6 

def power_balance_residual(P_load, Q_load, P_slack, Q_slack, D, R, X, V, Q_cable):
    """Compute the error in the energy balance at each time step.

    Args:
        P_load: torch tensor of shape=(T, L), active power of each load in kW
        Q_load: torch tensor of shape=(T, L), reactive power of each load in kvar
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices

    Returns:
        P_balance: torch tensor of shape=(T, ), P_slack - sum of loads - line losses in kW
        Q_balance: torch tensor of shape=(T, ), Q_slack - sum of loads - line losses + Q_cable in kvar
    """

    P_line = P_load @ D.to(P_load).T
    Q_line = Q_load @ D.to(P_load).T

    I2 = (P_line**2 + Q_line**2) / (3 * V.to(P_load)**2) #I = S_line.abs() / (3**0.5 * V)
    P_losses = (3 * R.to(P_load) * I2).sum(axis=-1) / 1000
    Q_losses = (3 * X.to(P_load) * I2).sum(axis=-1) / 1000

    P_balance = P_slack - P_load.sum(axis=-1) - P_losses
    Q_balance = Q_slack - Q_load.sum(axis=-1) - Q_losses + Q_cable

    return P_balance, Q_balance


import torch
from src.data.dataset import masked_mae
# from your file: build_grid_matrices, power_balance_residual


def physics_loss(P_load, Q_load, P_slack, Q_slack, D, R, X, V, Q_cable,
                 n_hidden=None, p_scale=1.0, q_scale=1.0):
    """Mean squared balance error per hidden load, in units of the data scale.
    Only time steps with at least one hidden load count (otherwise the
    residual does not depend on the model)."""
    P_res, Q_res = power_balance_residual(P_load, Q_load, P_slack, Q_slack,
                                          D, R, X, V, Q_cable)
    if n_hidden is None:
        n_hidden = torch.full_like(P_res, P_load.shape[-1])
    active = n_hidden > 0
    if not active.any():
        return P_res.sum() * 0.0                       # keeps the graph, no gradient
    n = n_hidden.clamp(min=1)
    p = ((P_res / n / p_scale) ** 2)[active].mean()
    q = ((Q_res / n / q_scale) ** 2)[active].mean()
    return p + q


def grid_constants(g):
    """
    Mayeul 30/11/2026: added this function. The goal is to plug it to train.py training loop. 
    D, R, X, V, Q_cable from one loaded .npz (dict g). Radial grid assumed (ie grid is a tree, without loop)
    """
    ei, ea, vn = g["edge_index"], g["edge_attr"], g["x_static"][:, 3]
    E = ei.shape[1] // 2                          # second half = reversed copies
    src, dst, attr = ei[0, :E], ei[1, :E], ea[:E]
    is_conn = attr[:, METER_EDGE] > 0.5           # meter-connection edges: no impedance

    G = nx.Graph()
    for e in range(E):
        a, b = int(src[e]), int(dst[e])
        if G.has_edge(a, b):
            raise ValueError(f"parallel edges between nodes {a} and {b}: "
                             "the line-to-path mapping would be ambiguous")
        G.add_edge(a, b, idx=e)

    slack = int(g["slack_node"])
    paths = nx.single_source_shortest_path(G, slack)      # tree from the slack

    branch = np.flatnonzero(~is_conn)                     # physical lines and switches
    row = {int(e): i for i, e in enumerate(branch)}
    ln = g["load_nodes"]
    D = np.zeros((len(branch), len(ln)), np.float32)
    for k, node in enumerate(ln):
        if int(node) not in paths:
            raise ValueError(f"load node {node} is not connected to the slack")
        p = paths[int(node)]
        for a, b in zip(p[:-1], p[1:]):
            e = G[a][b]["idx"]
            if not is_conn[e]:
                D[row[e], k] = 1

    R, X, Bus = attr[branch, 0], attr[branch, 1], attr[branch, 2]
    V = vn[src[branch]]                                   # kV
    supplied = np.array([int(src[e]) in paths and int(dst[e]) in paths for e in branch])
    Q_cable = float((V[supplied] ** 2 * Bus[supplied]).sum() / 1000)   # kvar

    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    return f(D), f(R), f(X), f(V), Q_cable


def build_constants(ds, device):
    """
    Mayeul 30/11/2026: added this function. The goal is to plug it to train.py training loop. 
    One entry per grid, indexed like d.grid (= position in ds.names).
    """
    out = []
    for g in ds.grids:
        D, R, X, V, Qc = grid_constants(g.get("phys", g)) 
        out.append(dict(D=D.to(device), R=R.to(device), X=X.to(device),
                        V=V.to(device), Qc=Qc,
                        ln=torch.as_tensor(g["load_nodes"], dtype=torch.long, device=device)))
    return out


def combined_loss(pred, d, consts, y_scale, penalty):
    """
    Mayeul 01/12/2026: computes masked MAE (defined in dataset.py), and adds Sondre's physical loss. 

    data loss (masked MAE, normalised) + penalty * physics loss (normalised).
    pred, d.y: [N, W, 2] normalised.  Returns total, data, physics.
    """
    data = masked_mae(pred, d.y, d.target_mask)
    if penalty == 0:
        return data, data, torch.zeros_like(data)

    B = d.num_graphs
    slack = d.slack_pq.view(B, -1, 2)                              # [B, W, 2] physical
    phys = 0.0
    for b in range(B):
        c = consts[int(d.grid[b])]
        idx = d.ptr[b] + c["ln"]                                   # load nodes, in column order of y
        p = (pred[idx, :, :2] * y_scale[:2]).transpose(0, 1)       # [W, L, 2] kW / kvar (V not used)
        t = (d.y[idx, :, :2] * y_scale[:2]).transpose(0, 1)
        hid = d.target_mask[idx].T                                 # [W, L] hidden on purpose
        full = torch.where(hid.unsqueeze(-1), p, t)                # prediction where hidden, else stored value
        n_hidden = hid.sum(-1)                                     # [W]
        P_full, Q_full = full.unbind(-1)             # [W, L, 2] kW / kvar
        phys = phys + physics_loss(P_full, Q_full, slack[b, :, 0], slack[b, :, 1],
                                   c["D"], c["R"], c["X"], c["V"], c["Qc"],
                                   n_hidden, y_scale[0], y_scale[1])
    phys = phys / B
    return data + penalty * phys, data, phys