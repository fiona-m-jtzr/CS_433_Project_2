#https://arxiv.org/pdf/1102.2950
#Based on the article "Kron Reduction of Graphs with Applications to Electrical Networks" by  F. Dörfler and F. Bullo


import numpy as np
import pandapower as pp
from pathlib import Path


def admittance_matrix(net):

    buses = sorted(set(net.line.from_bus) | set(net.line.to_bus))
    idx = {b: i for i, b in enumerate(buses)}
    Y = np.zeros((len(buses), len(buses)), dtype=complex)

    for bus1, bus2, r, x, length, parallel in zip(net.line.from_bus, net.line.to_bus, net.line.r_ohm_per_km,
                                         net.line.x_ohm_per_km, net.line.length_km, net.line.parallel):
        y = parallel / ((r+1j*x) * length)
        i, j = idx[bus1], idx[bus2]
        Y[i, i] += y
        Y[j, j] += y
        Y[i, j] -= y
        Y[j, i] -= y
    return Y, idx


def kron_reduction(Y, keep):

    keep = np.asarray(keep) #alpha, boundary nodes
    drop = np.setdiff1d(np.arange(Y.shape[0]), keep) #beta, interior nodes (junctions)
    Y_kk = Y[np.ix_(keep, keep)] #Q_alpha,alpha
    Y_kd = Y[np.ix_(keep, drop)] #Q_alpha,beta
    Y_dd = Y[np.ix_(drop, drop)] #Q_beta,beta

    return Y_kk - Y_kd @ np.linalg.solve(Y_dd, Y_kd.T) #Qred = Q[α, α] − Q[α, α)Q(α, α)^(−1) Q(α, α] (eq.2.1)




#TESTING:


if __name__ == "__main__":

    Y_test = np.array([[ 2, -1, -1],
                        [-1,  1,  0],
                        [-1,  0,  1]], dtype=float)
    print(kron_reduction(Y_test, [1, 2]))
    # Expected: [[ 0.5 -0.5]
    #            [-0.5  0.5]]


    grid_file = Path(__file__).resolve().parents[1] / "data" / "raw" / "grids" / "Alps-Rural__3341-29_0_2_grid.json"
    net = pp.from_json(grid_file)

    Y, idx = admittance_matrix(net)
    substation = idx[net.trafo.lv_bus.iloc[0]]
    houses = {idx[b] for b in net.load.bus}
    keep = sorted({substation} | houses)

    Y_reduced = kron_reduction(Y, keep)
    print(f'Buses before: {Y.shape[0]} | Buses after: {Y_reduced.shape[0]}')