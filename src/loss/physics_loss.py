import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx

from src.data.dataset import masked_mae

METER_EDGE = 6 


def line_voltage(V_load, D, V):
    """Estimate the voltage of each line from the voltage of the loads

    Args:
        V_load: torch tensor of shape=(T, K), voltage at each load i p.u
        D: torch tensor of shape=(E, K), from build_grid_matrices
        V: torch tensor of shape=(E, ), nominal line voltage in kV

    Returns:
        V_line: torch tensor of shape=(T, E), line voltage in kV: the mean voltage of the load supplied
                through the line 
    """

    D = D.to(V_load)
    n_loads = D.sum(dim=-1)
    V_mean = (V_load @ D.T) / n_loads.clamp(min=1)
    V_line_pu = torch.where(n_loads > 0, V_mean, torch.ones_like(V_mean))

    return V_line_pu * V.to(V_load) #p.u -> kV



def power_balance_residual(P_load, Q_load, V_load, P_slack, Q_slack, D, R, X, V, Q_cable):
    """Compute the power balance residual at each time step.

    Args:
        P_load: torch tensor of shape=(T, K), active power of each load in kW
        Q_load: torch tensor of shape=(T, K), reactive power of each load in kvar
        V_Load: torch tensor of shape=(T, K), voltage of each load in p.u
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices

    Returns:
        r_P: torch tensor of shape=(T, ), Residual = P_slack - sum of loads - line losses in kW
        r_Q: torch tensor of shape=(T, ), Residual = Q_slack - sum of loads - line losses + Q_cable in kvar
    """

    V_line = line_voltage(V_load, D, V)

    #Power flowing in the line at time step t 
    P_line = P_load @ D.to(P_load).T
    Q_line = Q_load @ D.to(P_load).T

    #Current in the line 
    I2 = (P_line**2 + Q_line**2) / (3 * V_line**2) # I^2 in A^2
    P_loss = (3 * R.to(P_load) * I2).sum(axis=-1) / 1000
    Q_loss = (3 * X.to(P_load) * I2).sum(axis=-1) / 1000

    r_P = P_slack - P_load.sum(axis=-1) - P_loss
    r_Q = Q_slack - Q_load.sum(axis=-1) - Q_loss + Q_cable

    return r_P, r_Q



def voltage_drop_residual(P_load, Q_load, V_load, D, R, X, V, V_slack=1.0):
    """Compute the voltage drop residual at each load and time step.

    Args:
        P_load: torch tensor of shape=(T, K), active power of each load in kW
        Q_load: torch tensor of shape=(T, K), reactive power of each load in kvar
        V_load: torch tensor of shape=(T, K), voltage at each load in p.u.
        D, R, X, V: grid constants from build_grid_matrices
        V_slack: torch tensor of shape=(T,1) or scalar, voltage at the slack in p.u.
    
    Returns:
        r_V: torch tensor of shape=(T, K), residual = (V_slack - V_load) - calculated voltage drop
    """

    V_line = line_voltage(V_load, D, V)

    #Power flowing in the line at time step t 
    P_line = P_load @ D.to(P_load).T
    Q_line = Q_load @ D.to(P_load).T

    #Ohms law per line: V_i - V_j = (RP + XQ) / V_line divided by the  nominal voltage -> p.u 
    dV_line = (R.to(P_load) * P_line + X.to(P_load) * Q_line) / (1000 * V_line * V.to(P_load))
    dV_ohm = dV_line @ D.to(P_load)

    r_V = (V_slack - V_load) - dV_ohm

    return r_V



def voltage_loss(P_load, Q_load, V_load, D, R, X, V, V_slack=1.0, V_scale=1.0, hidden=None):
    """Compute the physics voltage drop loss.
    Args:
        P_load: torch tensor of shape=(T, K), active power of each load in kW
        Q_load: torch tensor of shape=(T, K), reactive power of each load in kvar
        V_load: torch tensor of shape=(T, K), voltage at each load in p.u.
        D, R, X, V: grid constants from build_grid_matrices
        V_slack: torch tensor of shape=(T, 1) or scalar, voltage at the slack in p.u.
        V_scale: scalar, std of V in the trainig data in p.u, makes the loss unitless
        hidden: mask, compute loss only for predicted values
    
    Returns: 
        L_voltage: scalar torch tensor denoting the physics voltage drop loss, 
        L_voltage = mean over hidden (t, k) of (r^V_tk / V_scale)^2 (all entries if hidden is None)
    """
    r_V = voltage_drop_residual(P_load, Q_load, V_load, D, R, X, V, V_slack)
    z = (r_V / V_scale) ** 2
    if hidden is None:
        return z.mean()
    if not hidden.any():
        return z.sum() * 0.0                     # keeps the graph, no gradient
    return z[hidden].mean()

def physics_loss(P_load, Q_load, V_load, P_slack, Q_slack, D, R, X, V, Q_cable,
                 n_hidden=None, p_scale=1.0, q_scale=1.0):
    """Mean squared balance error per hidden load, in units of the data scale.
    Only time steps with at least one hidden load count (otherwise the
    residual does not depend on the model)."""
    P_res, Q_res = power_balance_residual(P_load, Q_load, V_load, P_slack, Q_slack,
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


def combined_loss(pred, d, consts, y_scale, y_shift, penalty, penalty_V):
    """
    Mayeul 01/12/2026: computes masked MAE (defined in dataset.py), and adds Sondre's physical loss. 

    data loss (masked MAE, normalised) + penalty * power balance loss + penalty_V * voltage drop loss.
    pred, d.y: [N, W, 3] normalised.  Returns total, data, physics, voltage drop loss.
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
        P_full, Q_full, V_full = full.unbind(-1)             # [W, L, 3] kW / kvar / p.u.
        phys = phys + physics_loss(P_full, Q_full, V_full, slack[b, :, 0], slack[b, :, 1],
                                   c["D"], c["R"], c["X"], c["V"], c["Qc"],
                                   n_hidden, y_scale[0], y_scale[1])
        volt = volt + voltage_loss(P_full, Q_full, V_full, c["D"], c["R"], c["X"], c["V"],
                                   V_scale=y_scale[2], hidden=hid)
        
    phys = phys / B
    volt = volt / B
    return data + penalty * phys + penalty_V * volt, data, phys, volt