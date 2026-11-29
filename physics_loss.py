import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import pandapower.topology as top


def build_grid_matrices(net, load_ids):
    """Build the grid constants from a pandapower network.

    Args:
        net: pandapower network (radial LV grid with one ext_grid as slack)
        load_ids: array of shape=(L, ), indices in net.load, in the same order as the loads in the data

    Returns:
        D: torch tensor of shape=(E, L), D[e, k] = 1 if line e lies on the path from the slack to load k
        R: torch tensor of shape=(E, ), resistance of each line in ohm
        X: torch tensor of shape=(E, ), reactance of each line in ohm
        V: torch tensor of shape=(E, ), nominal line voltage in kV
        Q_cable: scalar, reactive power produced by the cable capacitance in kvar
    """

    g = top.create_nxgraph(net)
    slack = net.ext_grid.bus.iloc[0]
    lines = list(net.line.index)

    D = np.zeros((len(lines), len(load_ids))) #tupple
    for k, load in enumerate(load_ids):
        path = nx.shortest_path(g, slack, net.load.bus[load])
        for a,b in zip(path[:-1], path[1:]):
            elem_type, idx = list(g[a][b])[0] 
            if elem_type == "line":                    
                D[lines.index(idx), k] = 1

    R = (net.line.r_ohm_per_km * net.line.length_km / net.line.parallel).to_numpy()
    X = (net.line.x_ohm_per_km * net.line.length_km / net.line.parallel).to_numpy()
    V = net.bus.vn_kv[net.line.from_bus].to_numpy()
    B_uS = 2 * np.pi * 50 * net.line.c_nf_per_km * net.line.length_km * net.line.parallel * 1e-3  
    Q_cable = float((V**2 * B_uS.to_numpy()).sum() / 1000)     

    dt = torch.float32   
    return (torch.tensor(D, dtype=dt), 
            torch.tensor(R, dtype=dt), 
            torch.tensor(X, dtype=dt), 
            torch.tensor(V, dtype=dt), 
            Q_cable)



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


def physics_loss(P_load, Q_load, P_slack, Q_slack, D, R, X, V, Q_cable, n_hidden=None):
    """Compute the physics loss: mean squared energy balance error, normalised by the number of loads.

    Args:
        P_load: torch tensor of shape=(T, L), active power of each load in kW
        Q_load: torch tensor of shape=(T, L), reactive power of each load in kvar
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices
        n_hidden: torch tensor of shape=(T, ) or scalar, number of unknown loads per time step.

    Returns:
        loss: scalar torch tensor denoting the physics loss
    """

    P_res, Q_res = power_balance_residual(P_load, Q_load, P_slack, Q_slack, D, R, X, V, Q_cable)
    if n_hidden is None:
        n_hidden = P_load.shape[-1]
    
    loss = ((P_res / n_hidden)**2).mean() + ((Q_res / n_hidden)**2).mean()

    return loss

def MSE_loss(pred, target, observed):
    """Compute the mean squared error on the masked entries only.

    Args:
        pred: torch tensor of shape=(T, L, 2), predicted P and Q
        target: torch tensor of shape=(T, L, 2), true P and Q
        observed: boolean torch tensor of shape=(T, L), True = include this entry in the loss

    Returns:
        MSE: scalar torch tensor denoting the mean squared error
    """

    MSE = F.mse_loss(pred[observed], target[observed])
    return MSE


def total_loss(pred, target, target_mask, visible, P_slack, Q_slack, D, R, X, V, Q_cable, penalty):
    """Compute the total loss: MSE on the hidden values + penalty * physics loss.
    In the physics loss, the true value is used where the model could see it,
    and the prediction everywhere else.

    Args:
        pred: torch tensor of shape=(T, L, 2), predicted P and Q in kW / kvar
        target: torch tensor of shape=(T, L, 2), true P and Q in kW / kvar
        target_mask: boolean torch tensor of shape=(T, L), True = hidden value, the MSE is computed here
        visible: boolean torch tensor of shape=(T, L), True = the model got this value as input
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices
        penalty: scalar denoting the weight of the physics loss (lambda)

    Returns:
        loss: scalar torch tensor denoting the total loss
    """

    assert not (visible & target_mask).any(), "visible and target_mask overlap"

    MSE = MSE_loss(pred, target, target_mask)

    full = torch.where(visible.unsqueeze(-1), target, pred)
    P_full, Q_full = full.unbind(dim=-1)

    n_hidden = (~visible).sum(dim=-1).clamp(min=1)
    physics = physics_loss(P_full, Q_full, P_slack, Q_slack, D, R, X, V, Q_cable, n_hidden)
    loss = MSE +  penalty * physics

    return loss

