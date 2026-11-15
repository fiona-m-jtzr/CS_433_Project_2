"""
Turn the output of run_grid_timeseries.py into training data.

One graph per grid (topology and impedances do not change over time), with time
series attached. A training sample is (grid, time step).

Nodes
  - one node per bus that is supplied from the slack
  - one node per load (= smart meter), connected to its bus by an edge of type "load"
    -> predictions are made per meter, even if several meters share a bus
Edges (both directions)
  - active lines, active transformers, closed bus-bus switches, load connections
  - edge_attr = [r_ohm, x_ohm, b_us, i_max_ka, one-hot type (line, trafo, switch, load)]
Node features (static)
  - [is_bus, is_load, is_slack, vn_kv] (+ optional nominal load size, see USE_NOMINAL_LOAD)
Inputs per time step
  - slack P, Q (substation measurement)                  -> u[t]  (2 values)
  - calendar features (hour, weekday, day of year, sin/cos) -> cal[t] (6 values)
Targets per time step
  - P, Q of every load node, in kW / kvar                -> y[t, load, 2]
  - observed[t, load]: True = real measurement, False = gap in the original data
    (y holds a filled value there; never use it as ground truth)

Output: data/<grid name>.npz, one file per grid. dataset.py loads them.
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from config import SIM_DIR as RESULTS_DIR, GNN_DIR as OUT_DIR

INPUT = "ext_grid"        
USE_NOMINAL_LOAD = False  
FREQ_HZ = 50 # constant in Swiss power grids

EDGE_TYPES = ["line", "trafo", "switch", "load"]


def read_ts(path):
    """OutputWriter csv (sep=';', index = time step) -> DataFrame."""
    return pd.read_csv(path, sep=";", index_col=0)


def onehot(kind):
    v = np.zeros(len(EDGE_TYPES), dtype=np.float32)
    v[EDGE_TYPES.index(kind)] = 1
    return v


def reachable(n_nodes, edges, start):
    """Nodes reachable from `start` over undirected edges (breadth-first search)."""
    adj = [[] for _ in range(n_nodes)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen, todo = {start}, deque([start])
    while todo:
        for nb in adj[todo.popleft()]:
            if nb not in seen:
                seen.add(nb)
                todo.append(nb)
    return seen


def build_grid(folder):
    bus = pd.read_csv(folder / "bus.csv", index_col=0)
    line = pd.read_csv(folder / "line.csv", index_col=0)
    ext = pd.read_csv(folder / "ext_grid.csv", index_col=0)
    load_bus = pd.read_csv(folder / "load_bus.csv", index_col=0)
    trafo = pd.read_csv(folder / "trafo.csv", index_col=0) if (folder / "trafo.csv").exists() else None
    switch = pd.read_csv(folder / "switch.csv", index_col=0) if (folder / "switch.csv").exists() else None

    if "in_service" in bus:
        bus = bus[bus.in_service.astype(bool)]
    bus_pos = {b: i for i, b in enumerate(bus.index)}          # pandapower bus id -> node
    n_bus = len(bus_pos)

    # ---- edges between buses -------------------------------------------------
    edges, attrs = [], []

    def add(a, b, r, x, bsh, imax, kind):
        if a in bus_pos and b in bus_pos:
            edges.append((bus_pos[a], bus_pos[b]))
            attrs.append(np.r_[r, x, bsh, imax, onehot(kind)].astype(np.float32))

    for l in line[line.active.astype(bool)].itertuples():
        par = getattr(l, "parallel", 1) or 1
        add(l.from_bus, l.to_bus,
            l.r_ohm_per_km * l.length_km / par,
            l.x_ohm_per_km * l.length_km / par,
            2 * np.pi * FREQ_HZ * l.c_nf_per_km * l.length_km * par * 1e-3,   # µS
            l.max_i_ka * par * getattr(l, "df", 1.0), "line")

    if trafo is not None:
        for t in trafo[trafo.active.astype(bool)].itertuples():
            par = getattr(t, "parallel", 1) or 1
            z_base = t.vn_lv_kv ** 2 / t.sn_mva                 # ohm, referred to LV side
            r = t.vkr_percent / 100 * z_base / par
            x = np.sqrt(max((t.vk_percent / 100) ** 2 - (t.vkr_percent / 100) ** 2, 0)) * z_base / par
            add(t.hv_bus, t.lv_bus, r, x, 0.0,
                t.sn_mva * par / (np.sqrt(3) * t.vn_lv_kv), "trafo")

    if switch is not None:
        bb = switch[(switch.et == "b") & switch.closed.astype(bool)]
        for s in bb.itertuples():
            add(s.bus, s.element, getattr(s, "z_ohm", 0.0), 0.0, 0.0, 0.0, "switch")

    # ---- keep only what is supplied from the slack -------------------------
    slack_bus = int(ext.bus.iloc[0])
    supplied = reachable(n_bus, edges, bus_pos[slack_bus])
    n_unsupplied = n_bus - len(supplied)

    # ---- load nodes ----------------------------------------------------------
    if "in_service" in load_bus:
        load_bus = load_bus[load_bus.in_service.astype(bool)]
    loads, load_nodes = [], []
    for load_id, b in load_bus.bus.items():
        if b in bus_pos and bus_pos[b] in supplied:
            node = n_bus + len(loads)
            loads.append(load_id)
            load_nodes.append(node)
            edges.append((bus_pos[b], node))
            attrs.append(np.r_[0, 0, 0, 0, onehot("load")].astype(np.float32))
    n_dropped_loads = len(load_bus) - len(loads)
    n_nodes = n_bus + len(loads)

    # ---- static node features -----------------------------------------------
    x = np.zeros((n_nodes, 4), dtype=np.float32)
    x[:n_bus, 0] = 1                                            # is_bus
    x[n_bus:, 1] = 1                                            # is_load
    x[bus_pos[slack_bus], 2] = 1                                # is_slack
    x[:n_bus, 3] = bus.vn_kv.to_numpy()
    x[n_bus:, 3] = [bus.vn_kv[load_bus.bus[l]] for l in loads]
    if USE_NOMINAL_LOAD:
        raise NotImplementedError("save net.load.p_mw in save_grid_physics first")

    edge_index = np.array(edges, dtype=np.int64).T                # [2, E]
    edge_attr = np.stack(attrs)
    edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)   # undirected
    edge_attr = np.concatenate([edge_attr, edge_attr])

    # ---- time series -----------------------------------------------------------
    p = pd.read_parquet(folder / "profiles_p_mw.parquet")
    q = pd.read_parquet(folder / "profiles_q_mvar.parquet")
    cols = [str(l) for l in loads]
    y = np.stack([p[cols].to_numpy(), q[cols].to_numpy()], axis=-1) * 1000   # MW -> kW
    T = len(p)

    mask_file = folder / "observed_mask.parquet"
    if mask_file.exists():
        observed = pd.read_parquet(mask_file)[cols].to_numpy().astype(bool)    # [T, loads]
    else:
        print(f"    {folder.name}: no observed_mask.parquet, treating all values as measured")
        observed = np.ones((T, len(cols)), dtype=bool)

    if INPUT == "ext_grid":
        u_p = read_ts(folder / "ts/res_ext_grid/p_mw.csv").sum(axis=1)
        u_q = read_ts(folder / "ts/res_ext_grid/q_mvar.csv").sum(axis=1)
    else:   # LV side of the trafo; flip sign so that positive = supply into the LV grid
        u_p = -read_ts(folder / "ts/res_trafo/p_lv_mw.csv").sum(axis=1)
        u_q = -read_ts(folder / "ts/res_trafo/q_lv_mvar.csv").sum(axis=1)
    u = np.stack([u_p.to_numpy()[:T], u_q.to_numpy()[:T]], axis=-1) * 1000     # kW, kvar

    ts = pd.DatetimeIndex(p.index).tz_convert("Europe/Zurich")      # local time drives behaviour
    hour = ts.hour + ts.minute / 60
    cal = np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                    np.sin(2 * np.pi * ts.dayofweek / 7), np.cos(2 * np.pi * ts.dayofweek / 7),
                    np.sin(2 * np.pi * ts.dayofyear / 365.25),
                    np.cos(2 * np.pi * ts.dayofyear / 365.25)], axis=-1)

    meters = pd.read_csv(folder / "meter_assignment.csv").set_index("load").meter_id
    info = dict(nodes=n_nodes, buses=n_bus, loads=len(loads), edges=edge_index.shape[1] // 2,
                steps=T, unsupplied_buses=n_unsupplied, dropped_loads=n_dropped_loads,
                gap_share_pct=round(100 * (1 - observed.mean()), 3))
    return dict(
        x_static=x, edge_index=edge_index, edge_attr=edge_attr,
        load_nodes=np.array(load_nodes, dtype=np.int64),
        slack_node=np.int64(bus_pos[slack_bus]),
        u=u.astype(np.float32), cal=cal.astype(np.float32), y=y.astype(np.float32),
        observed=observed,
        timestamps=p.index.astype(str).to_numpy(),
        load_ids=np.array(loads), meter_ids=meters.reindex(loads).astype(str).to_numpy(),
    ), info


def main():
    OUT_DIR.mkdir(exist_ok=True)
    folders = sorted(f for f in RESULTS_DIR.iterdir() if (f / "bus.csv").exists())
    rows = []
    for f in folders:
        try:
            data, info = build_grid(f)
        except Exception as e:
            print(f"{f.name}: FAILED {type(e).__name__}: {e}")
            continue
        np.savez_compressed(OUT_DIR / f"{f.name}.npz", **data)
        rows.append({"grid": f.name, **info})
        warn = (f"  ({info['dropped_loads']} loads on unsupplied buses dropped)"
                if info["dropped_loads"] else "")
        print(f"{f.name}: {info['nodes']} nodes, {info['edges']} edges, "
              f"{info['loads']} loads, {info['steps']} steps{warn}")
    pd.DataFrame(rows).to_csv(OUT_DIR / "grids.csv", index=False)


if __name__ == "__main__":
    main()