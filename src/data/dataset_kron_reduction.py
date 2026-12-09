"""
Imputation dataset on the KRON-REDUCED grid: the model sees only the meters and the
substation (slack), connected by their electrical coupling, instead of the full
physical graph with all buses and cable sections.

Drop-in replacement for ImputationDataset (src/data/dataset.py): same samples, same
features, same targets, same gaps; only the graph (x_static, edge_index, edge_attr,
load_nodes, slack_node) is different.

Why this graph
--------------
In a radial LV grid, the linearised power flow (LinDistFlow) gives the voltage drop at
meter i as
        dV_i ~ 1/V_n * sum_j ( Rs_ij * P_j + Xs_ij * Q_j )
with Rs, Xs the resistance / reactance of the cable path that meters i and j SHARE on
their way to the substation:
        Rs = D^T diag(R) D,   Xs = D^T diag(X) D            (D: lines x meters path matrix)
Rs, Xs are the grid's impedance matrix restricted to the meters (substation = reference),
i.e. the inverse of the Kron-reduced admittance matrix (Doerfler & Bullo, IEEE TCAS-I
2013). Eliminating the unmeasured buses this way keeps the electrical behaviour seen
from the meters; a GNN on the graph of the observed nodes follows Pagnier & Chertkov,
"Physics-Informed Graphical Neural Network for Parameter & State Estimations in Power
Systems" (arXiv:2102.06349).

Graph
-----
Nodes (meters first, in the column order of y, then the slack):
    0 .. L-1   meters       x_static = [0, 1, 0, vn_kv]
    L          substation   x_static = [1, 0, 1, vn_kv]
Edges (both directions):
    meter - meter   each meter to its k electrically closest meters on the same feeder
                    (Rs_ij > 0, smallest path resistance Rd_ij between them)
    meter - slack   every meter to the substation (busbar measurement in one hop)
edge_attr [E, 7] = [shared R, shared X, R between, X between] (Ohm)
                   + one-hot [meter-meter, meter-slack, unused]
    meter-meter:  [Rs_ij, Xs_ij, Rd_ij, Xd_ij]    Rd_ij = Rs_ii + Rs_jj - 2 Rs_ij
    meter-slack:  [0,     0,     Rs_ii, Xs_ii]    (shares nothing; distance = own path)
The last one-hot column (= METER_EDGE in dataset.py) is always 0, so the edge
standardisation of dataset.py applies to all edges, and edge_dim stays 7.

The physical graph is kept in g["phys"] for the physics loss (build_constants).

Usage
-----
    from src.data.dataset_kron_reduction import KronImputationDataset
    train = KronImputationDataset(train_grids, k_neighbours=8, steps=..., window=..., ...)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root
from config import PRO_DIR
from src.data.dataset import ImputationDataset, fit_stats, year
from src.physics.physics_loss import grid_constants

EDGE_TYPES = ["meter-meter", "meter-slack", "unused"]
PHYS_KEYS = ("x_static", "edge_index", "edge_attr", "load_nodes", "slack_node")


def onehot(kind):
    v = np.zeros(len(EDGE_TYPES), dtype=np.float32)
    v[EDGE_TYPES.index(kind)] = 1
    return v


def coupling(g):
    """Shared and between-meter resistance / reactance, [L, L] each, in Ohm."""
    D, R, X, _, _ = grid_constants(g)                 # path matrix of the physical graph
    D, R, X = D.numpy(), R.numpy(), X.numpy()
    Rs = D.T @ (R[:, None] * D)                       # shared path resistance
    Xs = D.T @ (X[:, None] * D)
    Rp, Xp = np.diag(Rs), np.diag(Xs)                 # each meter's path to the substation
    Rd = Rp[:, None] + Rp[None, :] - 2 * Rs           # resistance of the path between i and j
    Xd = Xp[:, None] + Xp[None, :] - 2 * Xs
    return Rs, Xs, Rd, Xd


def kron_graph(g, k=8):
    """Grid dict g (from the .npz, physical graph) -> same dict with the reduced graph."""
    Rs, Xs, Rd, Xd = coupling(g)
    L = len(Rs)
    ids = np.arange(L)

    # meter - meter: k electrically closest meters on the same feeder, made symmetric
    pairs = set()
    for i in range(L):
        cand = ids[(Rs[i] > 0) & (ids != i)]          # shares at least one cable with i
        near = cand[np.argsort(Rd[i, cand], kind="stable")[:k]]
        pairs |= {(int(j), i) for j in near} | {(i, int(j)) for j in near}
    edges, attrs = [], []
    for j, i in sorted(pairs):                        # message j -> i
        edges.append((j, i))
        attrs.append(np.r_[Rs[i, j], Xs[i, j], Rd[i, j], Xd[i, j], onehot("meter-meter")])

    # meter - slack, both directions
    s = L
    for i in range(L):
        a = np.r_[0.0, 0.0, Rs[i, i], Xs[i, i], onehot("meter-slack")]
        edges += [(i, s), (s, i)]
        attrs += [a, a]

    vn = g["x_static"][:, 3]
    x_static = np.zeros((L + 1, 4), np.float32)
    x_static[:L, 1] = 1                                # is_meter
    x_static[L, [0, 2]] = 1                            # is_bus, is_slack
    x_static[:L, 3] = vn[g["load_nodes"]]
    x_static[L, 3] = vn[int(g["slack_node"])]

    out = dict(g)                                      # time series etc. unchanged
    out.update(
        x_static=x_static,
        edge_index=np.array(edges, dtype=np.int64).T,  # [2, E]
        edge_attr=np.stack(attrs).astype(np.float32),  # [E, 7]
        load_nodes=np.arange(L, dtype=np.int64),       # meters = first L nodes, order of y
        slack_node=np.int64(L),
        phys={k_: g[k_] for k_ in PHYS_KEYS},          # physical graph for the physics loss
    )
    return out


class KronImputationDataset(ImputationDataset):
    """ImputationDataset on the Kron-reduced graph (see module docstring).
    k_neighbours: number of electrically closest meters each meter is connected to."""

    def __init__(self, grids, k_neighbours=8, **kwargs):
        super().__init__(grids, **kwargs)              # loads the .npz files, builds the windows
        self.k_neighbours = k_neighbours
        self.grids = [kron_graph(g, k_neighbours) for g in self.grids]


if __name__ == "__main__":
    grids = sorted(p.stem for p in PRO_DIR.glob("*.npz"))[:5]
    train = KronImputationDataset(grids, k_neighbours=8, steps=year(2023), window=96, stride=96)
    train.stats = fit_stats(train)
    for name, g in zip(train.names, train.grids):
        p = g["phys"]
        print(f"{name}: physical {len(p['x_static'])} nodes / {p['edge_index'].shape[1] // 2} edges"
              f"  ->  reduced {len(g['x_static'])} nodes / {g['edge_index'].shape[1] // 2} edges")
    s = train.sample(0)
    for k in ["x", "x_static", "edge_index", "edge_attr", "y", "target_mask"]:
        print(f"  {k:12s} {s[k].shape}")