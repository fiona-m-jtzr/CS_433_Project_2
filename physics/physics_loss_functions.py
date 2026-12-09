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



def power_loss(P_load, Q_load, V_load, P_slack, Q_slack, D, R, X, V, Q_cable, n_hidden):
    """Compute the physics power balance loss: mean squared power balance residual per hidden load 

    Args:
        P_load: torch tensor of shape=(T, K), active power of each load in kW
        Q_load: torch tensor of shape=(T, K), reactive power of each load in kvar
        V_load: torch tensor of shape=(T, K), voltage of each load in p.u
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices
        n_hidden: torch tensor of shape=(T, ) or scalar, number of hidden loads per time step
    
    Returns:
        L_power: scalar torch tensor denoting the physics power balance loss, L_power = 1/T sum_t [ (r^P_t / n_t)^2 + (r^Q_t / n_t)^2 ]
    """

    r_P, r_Q = power_balance_residual(P_load, Q_load, V_load, P_slack, Q_slack, D, R, X, V, Q_cable)
    L_power = ((r_P / n_hidden)**2 + (r_Q / n_hidden)**2).mean() #Normalize the res. Divides the residual by n_hidden, giving the average error per hidden load.                                 Otherwise, time steps with many hidden loads would get a larger loss 

    return L_power



def voltage_loss(P_load, Q_load, V_load, D, R, X, V, V_slack=1.0, V_scale=1.0):
    """Compute the physics voltage drop loss: mean squared voltage drop residual over all loads and time steps.

    Args:
        P_load: torch tensor of shape=(T, K), active power of each load in kW
        Q_load: torch tensor of shape=(T, K), reactive power of each load in kvar
        V_load: torch tensor of shape=(T, K), voltage at each load in p.u.
        D, R, X, V: grid constants from build_grid_matrices
        V_slack: torch tensor of shape=(T, 1) or scalar, voltage at the slack in p.u.
        V_scale: scalar, std of V in the trainig data in p.u, makes the loss unitless
    
    Returns: 
        L_voltage: scalar torch tensor denoting the physics voltage drop loss, L_voltage = 1/(T K) sum_t sum_k [ (r^V_tk / V_scale)^2 ]
    """
    r_V = voltage_drop_residual(P_load, Q_load, V_load, D, R, X, V, V_slack)
    L_voltage = ((r_V / V_scale)**2).mean()

    return L_voltage



def mse_loss(pred, target, mask):
    """Compute the mean squared error on the masked entries only.

    Args:
        pred: torch tensor of shape=(T, K, 3), predicted P, Q and V
        target: torch tensor of shape=(T, K, 3), measured P, Q and V
        mask: boolean torch tensor of shape=(T, K), True = include this entry in the loss

    Returns:
        L_mse: scalar torch tensor denoting the mean squared error
    """

    L_mse = F.mse_loss(pred[mask], target[mask])
    return L_mse



def total_loss(pred, target, target_mask, visible, P_slack, Q_slack, D, R, X, V, Q_cable, lam, 
               lam_V=0.0, V_scale=1.0):
    """Compute the total loss: MSE on the hidden values + lam * L_power + lam_V * L_voltage.
    In the physics losses, the measured value is used where the model could see it,
    and the prediction everywhere else.

    Args:
        pred: torch tensor of shape=(T, K, 3), predicted P, Q and V in kW / kvar / p.u
        target: torch tensor of shape=(T, K, 3), measured P, Q and V in kW / kvar / p.u
        target_mask: boolean torch tensor of shape=(T, K), True = hidden value, the MSE is computed here
        visible: boolean torch tensor of shape=(T, K), True = the model got this value as input
        P_slack: torch tensor of shape=(T, ), active power measured at the substation in kW
        Q_slack: torch tensor of shape=(T, ), reactive power measured at the substation in kvar
        D, R, X, V, Q_cable: grid constants from build_grid_matrices
        lam: scalar denoting the weight of the power balance physics loss
        lam_V: scalar denoting the weight of the voltage physics loss
        V_scale: scalar, std of V in the training data in p.u, makes the loss unitless
    
    Returns:
        L_total: scalar torch tensor denoting the total loss, L_total = MSE + lam * L_power + lam_V * L_voltage
    """

    assert not (visible & target_mask).any(), "visible and target_mask overlap"

    L_mse = mse_loss(pred, target, target_mask)

    P_measured, Q_measured, V_measured = target.unbind(dim=-1) # measured values
    P_pred, Q_pred, V_pred = pred.unbind(dim=-1) # model prediction

    # Merged measured and predicted values: measured value where the model could see it, prediction everywhere else
    P_merged = torch.where(visible, P_measured, P_pred)
    Q_merged = torch.where(visible, Q_measured, Q_pred)
    V_merged = torch.where(visible, V_measured, V_pred)

    n_hidden = (~visible).sum(dim=-1).clamp(min=1) #number of hidden loads per time step
    L_power = power_loss(P_merged, Q_merged, V_merged, P_slack, Q_slack, D, R, X, V, Q_cable, n_hidden)
    L_voltage = voltage_loss(P_merged, Q_merged, V_merged, D, R, X, V, V_scale=V_scale)

    L_total = L_mse + lam * L_power + lam_V * L_voltage

    return L_total

