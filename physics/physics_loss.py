import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import pandapower.topology as top


def build_grid_matrices(net, load_ids):

    g = top.create_nxgraph(net)
    slack = net.ext_grid.bus.iloc[0]
    lines = list(net.line.index)

    D = np.zeros((len(lines), len(load_ids))) #tupple
    for k, load in enumerate(load_ids):
        path = nx.shortest_path(g, slack, net.load.bus[load])
        for a,b in zip(path[:-1], path[1:]):
            _, idx = list(g[a][b])[0]
            D[lines.index(idx), k] = 1

    resistance_ohm = (net.line.r_ohm_per_km * net.line.length_km / net.line.parallel).to_numpy()
    reactance_ohm = (net.line.x_ohm_per_km * net.line.length_km / net.line.parallel).to_numpy()
    vnom_kV = net.bus.vn_kv[net.line.from_bus].to_numpy()
    B_uS = 2 * np.pi * 50 * net.line.c_nf_per_km * net.line.length_km * net.line.parallel * 1e-3  
    Q_cable = float((vnom_kV**2 * B_uS.to_numpy()).sum() / 1000)     

    return torch.tensor(D), torch.tensor(resistance_ohm), torch.tensor(reactance_ohm), torch.tensor(vnom_kV), float(net.trafo.pfe_kw.sum()), Q_cable



def power_balance_residual(P_load, Q_load, P_slack, Q_slack, D, R, X, V, P_fe, Q_cable):
    P_line = P_load @ D.T
    Q_line = Q_load @ D.T
    S_line = P_line + 1j*Q_line

    I = S_line.abs() / (3**0.5 * V)
    P_losses = (3 * R * I**2).sum(axis=1) / 1000
    Q_losses = (3 * X * I**2).sum(axis=1) / 1000

    P_balance = P_slack - P_load.sum(axis=1) - P_losses - P_fe
    Q_balance = Q_slack - Q_load.sum(axis=1) - Q_losses + Q_cable

    return P_balance, Q_balance


def physics_loss(P_load, Q_load, P_slack, Q_slack, D, R, X, V, P_fe, Q_cable):
    P_res, Q_res = power_balance_residual(P_load, Q_load, P_slack, Q_slack, D, R, X, V, P_fe, Q_cable)
    loss = (P_res**2).mean() + (Q_res**2).mean()
    return loss

def MSE_loss(pred, target, observed): 
    MSE = F.mse_loss(pred[observed], target[observed])
    return MSE


def total_loss(pred, target, observed, P_slack, Q_slack, D, R, X, V, P_fe, Q_cable, penalty):

    P_pred, Q_pred = pred.unbind(dim=-1)
    MSE = MSE_loss(pred, target, observed)
    physics = physics_loss(P_pred, Q_pred, P_slack, Q_slack, D, R, X, V, P_fe, Q_cable)
    loss = MSE +  penalty * physics

    return loss

