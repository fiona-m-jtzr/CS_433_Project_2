"""
Kron reduction of a grid's admittance matrix: eliminate the buses without measurement
(junctions), keep the substation and the meter buses.

Based on F. Doerfler and F. Bullo, "Kron Reduction of Graphs with Applications to
Electrical Networks", IEEE Trans. Circuits and Systems I, 2013 (arXiv:1102.2950).

kron_reduction() is used by src/data/dataset_kron_reduction.py (neighbours="direct").
This module imports only numpy, so the training code does not load pandapower.

    python -m src.data.kron_reduction          # test on a small matrix and on one grid
"""
import numpy as np


def admittance_matrix(net):
    """Complex admittance matrix (weighted Laplacian) of the lines of a pandapower net.
    Returns Y and the mapping pandapower bus -> row of Y."""
    buses = sorted(set(net.line.from_bus) | set(net.line.to_bus))
    idx = {b: i for i, b in enumerate(buses)}
    Y = np.zeros((len(buses), len(buses)), dtype=complex)

    for bus1, bus2, r, x, length, parallel in zip(net.line.from_bus, net.line.to_bus, net.line.r_ohm_per_km,
                                                  net.line.x_ohm_per_km, net.line.length_km, net.line.parallel):
        y = parallel / ((r + 1j * x) * length)
        i, j = idx[bus1], idx[bus2]
        Y[i, i] += y
        Y[j, j] += y
        Y[i, j] -= y
        Y[j, i] -= y
    return Y, idx


def kron_reduction(Y, keep):
    """Reduced matrix on the kept nodes (Schur complement, eq. 2.1 of Doerfler & Bullo):
    Y_red = Y[keep, keep] - Y[keep, drop] Y[drop, drop]^-1 Y[drop, keep]."""
    keep = np.asarray(keep)                                  # alpha: boundary nodes (kept)
    drop = np.setdiff1d(np.arange(Y.shape[0]), keep)         # beta: interior nodes (junctions)
    Y_kk = Y[np.ix_(keep, keep)]
    if len(drop) == 0:                                       # nothing to eliminate
        return Y_kk
    Y_kd = Y[np.ix_(keep, drop)]
    Y_dd = Y[np.ix_(drop, drop)]
    return Y_kk - Y_kd @ np.linalg.solve(Y_dd, Y_kd.T)


if __name__ == "__main__":
    import pandapower as pp                                  # only for this test

    from config import GRID_JSON_DIR

    Y_test = np.array([[ 2, -1, -1],
                       [-1,  1,  0],
                       [-1,  0,  1]], dtype=float)
    print(kron_reduction(Y_test, [1, 2]))
    # Expected: [[ 0.5 -0.5]
    #            [-0.5  0.5]]

    grid_file = GRID_JSON_DIR / "Alps-Rural__3341-29_0_2_grid.json"
    if not grid_file.exists():
        raise FileNotFoundError(f"no grid file at {grid_file}")
    net = pp.from_json(str(grid_file))

    Y, idx = admittance_matrix(net)
    substation = idx[net.trafo.lv_bus.iloc[0]]
    houses = {idx[b] for b in net.load.bus}
    keep = sorted({substation} | houses)

    Y_reduced = kron_reduction(Y, keep)
    print(f"Buses before: {Y.shape[0]} | Buses after: {Y_reduced.shape[0]}")