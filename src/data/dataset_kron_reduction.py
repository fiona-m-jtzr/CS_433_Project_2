"""
Imputation dataset on the KRON-REDUCED grid: the model sees only the meters and the
substation (slack), connected by their electrical coupling after the unmeasured buses
(junctions, cable joints) have been eliminated, instead of the full physical graph.

Drop-in replacement for ImputationDataset (src/data/dataset.py): same samples, same
features, same targets, same gaps; only the graph (x_static, edge_index, edge_attr,
load_nodes, slack_node) is different.

Kron reduction
--------------
The grid's admittance matrix Y (a complex weighted Laplacian, one row per bus) is reduced
onto the buses we keep (the substation and the buses with a meter) by eliminating all
others with the Schur complement (src/data/kron_reduction.py):
        Y_red = Y[keep, keep] - Y[keep, drop] Y[drop, drop]^-1 Y[drop, keep]
(F. Doerfler and F. Bullo, "Kron Reduction of Graphs with Applications to Electrical
Networks", IEEE TCAS-I, 2013). Y_red describes the grid exactly as seen from the kept
buses. Its off-diagonal entry is non-zero exactly when two kept buses are connected through
eliminated buses only, i.e. when they are DIRECT electrical neighbours; in a radial LV grid
these are the adjacent meters along the cables. A GNN on the graph of the observed nodes
follows Pagnier & Chertkov, "Physics-Informed Graphical Neural Network for Parameter &
State Estimations in Power Systems" (arXiv:2102.06349).

Y is built from the processed .npz graph (step 4), so that the reduction uses exactly the
same network as the rest of the pipeline: active lines only, closed bus-bus switches
(zero impedance: their buses are merged), and only what the substation supplies.

Graph
-----
Nodes (meters first, in the column order of y, then the slack):
    0 .. L-1   meters       x_static = [0, 1, 0, vn_kv]
    L          substation   x_static = [1, 0, 1, vn_kv]
Edges (both directions), between nodes u, v on buses b(u), b(v):
    meter - meter   b(u) != b(v) and Y_red[b(u), b(v)] != 0   (direct neighbours)
    meter - slack   the same, with the substation bus
    same bus        b(u) == b(v): several meters on one bus, or a meter on the busbar
edge_attr [E, 7] = [R, X, G, B] + one-hot [meter-meter, meter-slack, same bus]
    y = -Y_red[b(u), b(v)] = G + jB    the reduced admittance between the two buses (S)
    1/y = R + jX                       the equivalent series impedance (Ohm)
    same bus: all four values 0 (zero impedance). The last one-hot column is METER_EDGE of
    dataset.py, so these edges are not standardised, like the meter connections of the
    physical graph; edge_dim stays 7.

The physical graph is kept in g["phys"] for the physics loss (build_constants).

Usage
-----
    from src.data.dataset_kron_reduction import KronImputationDataset
    train = KronImputationDataset(train_grids, steps=..., window=..., ...)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root
from config import PRO_DIR
from src.data.dataset import ImputationDataset, METER_EDGE, fit_stats, year
from src.data.kron_reduction import kron_reduction

EDGE_TYPES = ["meter-meter", "meter-slack", "same-bus"]        # same-bus = column METER_EDGE
PHYS_KEYS = ("x_static", "edge_index", "edge_attr", "load_nodes", "slack_node")
ZERO = 1e-12                                                   # impedance treated as 0 (Ohm)


def onehot(kind):
    v = np.zeros(len(EDGE_TYPES), dtype=np.float32)
    v[EDGE_TYPES.index(kind)] = 1
    return v


def bus_admittance(g):
    """Admittance matrix of the buses of the .npz graph g (complex, Siemens).
    Zero-impedance branches (closed switches) and meter connections merge their end
    nodes into one bus. Returns Y and, for every node of g, its row in Y."""
    ei, ea = g["edge_index"], g["edge_attr"]
    E = ei.shape[1] // 2                                       # second half = reversed copies
    src, dst, attr = ei[0, :E], ei[1, :E], ea[:E]
    z = attr[:, 0] + 1j * attr[:, 1]                           # R + jX of each branch (Ohm)
    merge = (attr[:, METER_EDGE] > 0.5) | (np.abs(z) < ZERO)

    parent = list(range(len(g["x_static"])))                  # union-find over the nodes
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, m in zip(src, dst, merge):
        if m:
            parent[find(int(a))] = find(int(b))

    roots = sorted({find(n) for n in range(len(parent))})
    row = {r: i for i, r in enumerate(roots)}
    node_bus = np.array([row[find(n)] for n in range(len(parent))])

    Y = np.zeros((len(roots), len(roots)), dtype=complex)
    for a, b, zz, m in zip(src, dst, z, merge):
        i, j = node_bus[int(a)], node_bus[int(b)]
        if m or i == j:
            continue
        y = 1 / zz
        Y[i, i] += y
        Y[j, j] += y
        Y[i, j] -= y
        Y[j, i] -= y
    return Y, node_bus


def kron_graph(g):
    """Grid dict g (from the .npz, physical graph) -> same dict with the Kron-reduced graph."""
    Y, node_bus = bus_admittance(g)
    L = len(g["load_nodes"])
    bus = np.r_[node_bus[g["load_nodes"]], node_bus[int(g["slack_node"])]]   # bus of each new node

    # only the buses supplied from the substation: an unsupplied island would make Y[drop, drop]
    # singular (step 4 keeps such buses in the graph, but no meter on them)
    supplied, todo = {int(bus[-1])}, [int(bus[-1])]
    while todo:
        i = todo.pop()
        for j in np.flatnonzero(Y[i] != 0):
            if int(j) not in supplied:
                supplied.add(int(j))
                todo.append(int(j))
    sub = sorted(supplied)
    Y = Y[np.ix_(sub, sub)]
    bus = np.array([sub.index(int(b)) for b in bus])          # rows in the supplied Y
    keep = sorted(set(bus.tolist()))
    Y_red = kron_reduction(Y, keep)
    k = np.array([keep.index(b) for b in bus])                 # row of Y_red for each new node
    tol = 1e-9 * np.abs(Y_red).max()

    edges, attrs = [], []
    for u in range(L + 1):
        for v in range(u + 1, L + 1):
            kind = "meter-slack" if v == L else "meter-meter"
            if bus[u] == bus[v]:                                # same bus: zero impedance
                a = np.r_[0.0, 0.0, 0.0, 0.0, onehot("same-bus")]
            else:
                y = -Y_red[k[u], k[v]]
                if abs(y) <= tol:                               # not direct neighbours
                    continue
                zz = 1 / y
                a = np.r_[zz.real, zz.imag, y.real, y.imag, onehot(kind)]
            edges += [(u, v), (v, u)]
            attrs += [a, a]

    vn = g["x_static"][:, 3]
    x_static = np.zeros((L + 1, 4), np.float32)
    x_static[:L, 1] = 1                                         # is_meter
    x_static[L, [0, 2]] = 1                                     # is_bus, is_slack
    x_static[:L, 3] = vn[g["load_nodes"]]
    x_static[L, 3] = vn[int(g["slack_node"])]

    out = dict(g)                                               # time series etc. unchanged
    out.update(
        x_static=x_static,
        edge_index=np.array(edges, dtype=np.int64).T,           # [2, E]
        edge_attr=np.stack(attrs).astype(np.float32),           # [E, 7]
        load_nodes=np.arange(L, dtype=np.int64),                # meters = first L nodes, order of y
        slack_node=np.int64(L),
        phys={k_: g[k_] for k_ in PHYS_KEYS},                   # physical graph for the physics loss
    )
    return out


class KronImputationDataset(ImputationDataset):
    """ImputationDataset on the Kron-reduced graph (see module docstring)."""

    def __init__(self, grids, **kwargs):
        super().__init__(grids, **kwargs)                      # loads the .npz files, builds the windows
        self.grids = [kron_graph(g) for g in self.grids]


if __name__ == "__main__":
    grids = sorted(p.stem for p in PRO_DIR.glob("*.npz"))[:5]
    train = KronImputationDataset(grids, steps=year(2023), window=96, stride=96)
    train.stats = fit_stats(train)
    for name, g in zip(train.names, train.grids):
        p = g["phys"]
        print(f"{name}: physical {len(p['x_static'])} nodes / {p['edge_index'].shape[1] // 2} edges"
              f"  ->  reduced {len(g['x_static'])} nodes / {g['edge_index'].shape[1] // 2} edges")
    s = train.sample(0)
    for k in ["x", "x_static", "edge_index", "edge_attr", "y", "target_mask"]:
        print(f"  {k:12s} {s[k].shape}")