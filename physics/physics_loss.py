import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import pandapower.topology as top


def build_grid_matrices(net, load_ids):
    """Build the grid constants from a pandapower network.

    Args:
        net: pandapower network (radial LV grid with one ext_grid as slack)
        load_ids: array of shape=(K, ), indices in net.load, in the same order as the loads in the data

    Returns:
        D: torch tensor of shape=(E, K), D[e, k] = 1 if line e lies on the path from the slack to load k
        R: torch tensor of shape=(E, ), resistance of each line in ohm
        X: torch tensor of shape=(E, ), reactance of each line in ohm
        V: torch tensor of shape=(E, ), nominal line voltage in kV
        Q_cable: float, reactive power produced by the cable capacitance in kvar
    """

    g = top.create_nxgraph(net)
    slack_bus = net.ext_grid.bus.iloc[0]
    lines = net.line
    line_ids = list(lines.index)

    #D: Which line supply which load 
    # For each load, find the path from the substation and set D[e, k] = 1
    # for every line e on that path (all other entries stay 0)
    D = np.zeros((len(line_ids), len(load_ids)))
    for k, load_id in enumerate(load_ids):
        path = nx.shortest_path(g, slack_bus, net.load.bus[load_id])
        for a, b in zip(path[:-1], path[1:]):
            elem_type, idx = list(g[a][b])[0]
            if elem_type == "line":
                D[line_ids.index(idx), k] = 1

    n_parallel = lines.parallel
    length = lines.length_km
    omega = 2*np.pi*50

    R = (lines.r_ohm_per_km * length / n_parallel).to_numpy()
    X = (lines.x_ohm_per_km * length / n_parallel).to_numpy()
    V = net.bus.vn_kv[lines.from_bus].to_numpy()

    C_nF = lines.c_nf_per_km * length * n_parallel
    B_uS = (omega * C_nF * 1e-3).to_numpy()
    Q_cable = float((V**2 * B_uS).sum() / 1000) # C is per phase, Vph = Vll/sqrt3. 3 cancels out

    dt = torch.float32   
    return (torch.tensor(D, dtype=dt), 
            torch.tensor(R, dtype=dt), 
            torch.tensor(X, dtype=dt), 
            torch.tensor(V, dtype=dt), 
            Q_cable)



def power_balance_residual(P_load, Q_load, P_slack, Q_slack, D, R, X, V, Q_cable):
    """Compute the power balance residual at each time step.

    Args:
        P_load: torch tensor of shape=(T, K), active power of each load in kW
        Q_load: torch tensor of shape=(T, K), reactive power of each load in kvar
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices

    Returns:
        r_P: torch tensor of shape=(T, ), Residual = P_slack - sum of loads - line losses in kW
        r_Q: torch tensor of shape=(T, ), Residual = Q_slack - sum of loads - line losses + Q_cable in kvar
    """

    #Power flowing in the line at time step t 
    P_line = P_load @ D.to(P_load).T
    Q_line = Q_load @ D.to(P_load).T

    #Current in the line 
    I2 = (P_line**2 + Q_line**2) / (3 * V.to(P_load)**2) # I^2 in A^2
    P_loss = (3 * R.to(P_load) * I2).sum(axis=-1) / 1000
    Q_loss = (3 * X.to(P_load) * I2).sum(axis=-1) / 1000

    r_P = P_slack - P_load.sum(axis=-1) - P_loss
    r_Q = Q_slack - Q_load.sum(axis=-1) - Q_loss + Q_cable

    return r_P, r_Q



def physics_loss(P_load, Q_load, P_slack, Q_slack, D, R, X, V, Q_cable, n_hidden):
    """Compute the physics loss: mean squared power balance residual per hidden load 

    Args:
        P_load: torch tensor of shape=(T, K), active power of each load in kW
        Q_load: torch tensor of shape=(T, K), reactive power of each load in kvar
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices
        n_hidden: torch tensor of shape=(T, ) or scalar, number of hidden loads per time step
    
    Returns:
        L_phys: scalar torch tensor denoting the physics loss, L_phys = 1/T sum_t [ (r^P_t / n_t)^2 + (r^Q_t / n_t)^2 ]
    """

    r_P, r_Q = power_balance_residual(P_load, Q_load, P_slack, Q_slack, D, R, X, V, Q_cable)
    L_phys = ((r_P / n_hidden)**2 + (r_Q / n_hidden)**2).mean() #Normalize the res. Divides the residual by n_hidden, giving the average error per hidden load.                                 Otherwise, time steps with many hidden loads would get a larger loss 


    return L_phys



def mse_loss(pred, target, mask):
    """Compute the mean squared error on the masked entries only.

    Args:
        pred: torch tensor of shape=(T, K, 2), predicted P and Q
        target: torch tensor of shape=(T, K, 2), measured P and Q
        mask: boolean torch tensor of shape=(T, K), True = include this entry in the loss

    Returns:
        L_mse: scalar torch tensor denoting the mean squared error
    """

    L_mse = F.mse_loss(pred[mask], target[mask])
    return L_mse



def total_loss(pred, target, target_mask, visible, P_slack, Q_slack, D, R, X, V, Q_cable, lam):
    """Compute the total loss: MSE on the hidden values + lam * L_phys.
    In the physics loss, the measured value is used where the model could see it,
    and the prediction everywhere else.

    Args:
        pred: torch tensor of shape=(T, K, 2), predicted P and Q in kW / kvar
        target: torch tensor of shape=(T, K, 2), measured P and Q in kW / kvar
        target_mask: boolean torch tensor of shape=(T, K), True = hidden value, the MSE is computed here
        visible: boolean torch tensor of shape=(T, K), True = the model got this value as input
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices
        lam: scalar denoting the weight of the physics loss (lambda)

    Returns:
        L_total: scalar torch tensor denoting the total loss, L_total = MSE + lam * L_phys
    """

    assert not (visible & target_mask).any(), "visible and target_mask overlap"

    L_mse = mse_loss(pred, target, target_mask)

    P_measured, Q_measured = target.unbind(dim=-1) # measured values
    P_pred, Q_pred = pred.unbind(dim=-1) # model prediction

    # Merged measured and predicted values: measured value where the model could see it, prediction everywhere else
    P_merged = torch.where(visible, P_measured, P_pred)
    Q_merged = torch.where(visible, Q_measured, Q_pred)

    n_hidden = (~visible).sum(dim=-1).clamp(min=1) #number of hidden loads per time step
    L_phys = physics_loss(P_merged, Q_merged, P_slack, Q_slack, D, R, X, V, Q_cable, n_hidden)

    L_total = L_mse + lam * L_phys

    return L_total

