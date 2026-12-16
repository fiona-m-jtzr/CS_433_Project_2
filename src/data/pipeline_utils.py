"""Utils for downloading and building data"""


import random
import sys
from collections import Counter, deque
from pathlib import Path, PurePosixPath

import numpy as np
import pandapower as pp
import json
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries

import shutil
import pandas as pd
from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[1])) # project root
from config import METER_DIR, GRID_JSON_DIR as GRID_DIR, SIM_DIR as RESULTS_DIR, SEED, PRO_DIR as OUT_DIR


URL = "https://zenodo.org/records/21398769/files/dataset.zip?download=1"
OUT = METER_DIR
OUT.mkdir(parents=True, exist_ok=True)    # also creates data/raw/
N_METERS = 1000
INSTALLATION_TYPES = ["Apartment", "Single-family house"]
EXCLUDE_INJECTING = True
INJECTION_TOL_KWH = 0.0   # e.g. 1.0 to tolerate tiny metering artefacts


MAPPING = "size"          # "random" or "size" (largest meters -> largest grid loads)
RUN_TIMESERIES = True
MAX_STEPS = None          # e.g. 96*7 to test on one week first; None = full period

# Period and data quality
START, END = "2023-01-01", "2025-01-01"   # UTC; dataset covers 2023-2024
MIN_COVERAGE = 0.99       # drop meters with less valid data than this in the period
MAX_GAP_STEPS = 4         # interpolate gaps up to this many steps (4 x 15 min = 1 h)
GRID_SPLIT  = {"train": 0.7, "val": 0.15, "test": 0.15}   # share of the grids
METER_SPLIT = {"train": 0.4, "val": 0.3,  "test": 0.3}    # share of the meters


FREQ_HZ = 50 # constant in Swiss power grids

EDGE_TYPES = ["line", "switch", "load"]




# Utils for 02_download_smart_meters.py

def read_csv(z, name, **kw):
    """Read a semicolon-separated CSV straight out of the remote zip."""
    with z.open(name) as f:
        df = pd.read_csv(f, sep=";", **kw)
    # Normalise headers: "0_meter_id" / "kWh to grid" -> "meter_id" / "kwh_to_grid"
    df.columns = (
        df.columns.str.strip()
        .str.replace(r"^\d_", "", regex=True)
        .str.replace(" ", "_")
        .str.lower()
    )
    return df





# Utils for 03_smart_meters_to_grids.py

def read_meter(path):
    """Return one meter as a DataFrame with p_kw, q_kvar, indexed by UTC timestamp."""
    df = pd.read_csv(path, usecols=["timestamp_utc", "p_kw", "q_kvar"])
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.set_index("timestamp_utc").sort_index()
    return df[~df.index.duplicated()]


def load_all_meters(folder):
    """Return (p_mw, q_mvar, observed): DataFrames with one column per meter on a common
    index. `observed` is True where the meter really measured P and Q; False marks gaps
    that were interpolated or set to 0 (never use those as ground truth)."""
    files = sorted(f for f in folder.glob("*.csv") if f.stem != "metadata")
    if not files:
        raise FileNotFoundError(f"No meter .csv files in {folder.resolve()}")

    data = {f.stem: read_meter(f) for f in files}
    p = pd.concat({k: v["p_kw"] for k, v in data.items()}, axis=1)
    q = pd.concat({k: v["q_kvar"] for k, v in data.items()}, axis=1)

    # Fixed period on a regular 15-min grid, so missing time steps become NaN
    # (needed for the coverage check and for shifting reused meters by whole days).
    step = p.index.to_series().diff().median()
    idx = pd.date_range(pd.Timestamp(START, tz="UTC"), pd.Timestamp(END, tz="UTC"),
                        freq=step, inclusive="left")
    p, q = p.reindex(idx), q.reindex(idx)

    coverage = p.notna().mean()
    good = coverage[coverage >= MIN_COVERAGE].index
    dropped = len(coverage) - len(good)
    if dropped:
        print(f"Dropped {dropped} meters with < {MIN_COVERAGE:.0%} data in {START}..{END}")
    if len(good) == 0:
        raise ValueError("No meter left; lower MIN_COVERAGE or change START/END")
    p, q = p[good], q[good]

    # Real-gap mask, taken BEFORE any filling
    observed = p.notna() & q.notna()

    p = p.interpolate(limit=MAX_GAP_STEPS, limit_area="inside").fillna(0)
    q = q.interpolate(limit=MAX_GAP_STEPS, limit_area="inside").fillna(0)

    print(f"{len(good)} meters, {len(idx)} steps of {step / pd.Timedelta(minutes=1):.0f} min, "
          f"{idx[0]} -> {idx[-1]}, {1 - observed.to_numpy().mean():.3%} of values were gaps")
    # kW -> MW, kvar -> Mvar (load convention: positive = consumption)
    return p / 1000, q / 1000, observed


def assign(net, p_mw, mapping, rng):
    loads = net.load.index.to_numpy()
    meters = p_mw.columns.to_numpy()
    if len(loads) <= len(meters):
        chosen = rng.choice(meters, len(loads), replace=False)
    else:  # If more nodes in the network correspond to smart meters than are available, some meters are reused
        chosen = np.concatenate([meters, rng.choice(meters, len(loads) - len(meters))])

    if mapping == "size":
        loads = net.load.p_mw.sort_values().index.to_numpy()
        chosen = np.array(sorted(chosen, key=lambda m: p_mw[m].quantile(0.99)))
    else:
        rng.shuffle(chosen)
    return pd.DataFrame({"load": loads, "bus": net.load.loc[loads, "bus"].values,
                         "meter_id": chosen})


def build_profiles(p_mw, q_mvar, observed, assignment, rng):
    steps_per_day = int(pd.Timedelta(days=1) / p_mw.index.to_series().diff().median())
    p_cols, q_cols, m_cols, seen = {}, {}, {}, set()
    for row in assignment.itertuples():
        p = p_mw[row.meter_id].to_numpy().copy()
        q = q_mvar[row.meter_id].to_numpy().copy()
        m = observed[row.meter_id].to_numpy().copy()
        if row.meter_id in seen:  # reused meter -> shift P, Q AND mask by the same whole days
            shift = steps_per_day * int(rng.integers(1, 30))
            p, q, m = np.roll(p, shift), np.roll(q, shift), np.roll(m, shift)
        seen.add(row.meter_id)
        p_cols[row.load], q_cols[row.load], m_cols[row.load] = p, q, m
    p = pd.DataFrame(p_cols, index=p_mw.index)
    q = pd.DataFrame(q_cols, index=p_mw.index)
    mask = pd.DataFrame(m_cols, index=p_mw.index)
    return p, q, mask

def split_items(items, fractions, rng):
    """Randomly divide items into the splits (each split gets at least one item)."""
    items = list(rng.permutation(items))
    out, start, names = {}, 0, list(fractions)
    for i, name in enumerate(names):
        end = len(items) if i == len(names) - 1 else start + max(1, round(fractions[name] * len(items)))
        out[name] = [str(x) for x in items[start:end]]
        start = end
    return out



def _cols(df, wanted):
    """The wanted columns that exist in df (pandapower versions differ slightly)."""
    return [c for c in wanted if c in df.columns]
 
 
def _open_switch_elements(net, et):
    """Indices of lines (et='l') disconnected by an open switch."""
    if not len(net.switch):
        return set()
    sw = net.switch
    return set(sw.loc[(sw.et == et) & (~sw.closed.astype(bool)), "element"].astype(int))
 
 
def save_grid_physics(net, out):
    """Static grid data (topology, impedances, ratings, switching state): independent
    of P and Q. Column `active` = in service AND not cut off by an open switch."""
    bus = net.bus[_cols(net.bus, ["vn_kv", "in_service"])]
    bus.to_csv(out / "bus.csv")
    net.ext_grid[_cols(net.ext_grid, ["bus", "vm_pu", "va_degree", "in_service"])
                 ].to_csv(out / "ext_grid.csv")
    net.load[_cols(net.load, ["bus", "in_service"])].to_csv(out / "load_bus.csv")
 
    # Lines: parallel = number of identical cables in parallel (impedance / parallel)
    line = net.line[_cols(net.line, ["from_bus", "to_bus", "length_km", "r_ohm_per_km",
                                     "x_ohm_per_km", "c_nf_per_km", "max_i_ka",
                                     "parallel", "df", "in_service"])].copy()
    line["active"] = (net.line.in_service.astype(bool)
                      & ~net.line.index.isin(_open_switch_elements(net, "l")))
    line.to_csv(out / "line.csv")
 
    # All switches. et: 'b' = bus-bus (a closed one joins two buses with ~0 impedance),
    if len(net.switch):
        net.switch[_cols(net.switch, ["bus", "element", "et", "closed", "type", "z_ohm"])
                   ].to_csv(out / "switch.csv")
 
    n_off = (~line["active"]).sum()
    if n_off:
        print(f"    {n_off} lines inactive (out of service or open switch)")
 
 

def process_grid(grid_file, p_mw, q_mvar, observed, seed):
    rng = np.random.default_rng(seed)
    out = RESULTS_DIR / grid_file.stem
    out.mkdir(parents=True, exist_ok=True)
 
    net = pp.from_json(str(grid_file))

    if len(net.trafo) and net.ext_grid.bus.isin(net.trafo.hv_bus).any():
        raise ValueError(f"{grid_file.stem}: slack on the MV side; this pipeline expects it on the LV busbar")
    
    # Mute the transformer
    net.trafo["in_service"] = False
    net.bus.loc[net.trafo.hv_bus, "in_service"] = False
    
    print(f"\n=== {grid_file.stem}: {len(net.bus)} buses, {len(net.line)} lines, "
          f"{len(net.load)} loads")
    if len(net.load) == 0:
        print("    no loads, skipped")
        return None
 
    assignment = assign(net, p_mw, MAPPING, rng)
    assignment.to_csv(out / "meter_assignment.csv", index=False)
 
    p, q, mask = build_profiles(p_mw, q_mvar, observed, assignment, rng)
    if MAX_STEPS:
        p, q, mask = p.iloc[:MAX_STEPS], q.iloc[:MAX_STEPS], mask.iloc[:MAX_STEPS]
    p.rename(columns=str).to_parquet(out / "profiles_p_mw.parquet")
    q.rename(columns=str).to_parquet(out / "profiles_q_mvar.parquet")
    mask.rename(columns=str).to_parquet(out / "observed_mask.parquet")
    save_grid_physics(net, out)
 
    info = {"grid": grid_file.stem, "buses": len(net.bus), "lines": len(net.line),
            "loads": len(net.load),
            "meters_reused": int(assignment.meter_id.duplicated().sum()),
            "p_peak_mw": round(p.sum(axis=1).max(), 4),
            "q_peak_mvar": round(q.sum(axis=1).max(), 4),
            "gap_share_pct": round(100 * (1 - mask.to_numpy().mean()), 3),
            }
    if not RUN_TIMESERIES:
        return info
 
    # pandapower's DFData wants a plain 0..T-1 index and string column names
    p_ts = p.reset_index(drop=True).rename(columns=str)
    q_ts = q.reset_index(drop=True).rename(columns=str)
    load_ids = list(p.columns)
    ConstControl(net, "load", "p_mw", element_index=load_ids,
                 profile_name=p_ts.columns, data_source=DFData(p_ts))
    ConstControl(net, "load", "q_mvar", element_index=load_ids,
                 profile_name=q_ts.columns, data_source=DFData(q_ts))
 
    # ML inputs: P/Q at the slack (external grid = substation measurement).
    # Positive = power supplied to the grid; includes all line losses.
    # The targets (P/Q per meter) are the profiles saved above.

    ts_dir = out / "ts"
    ow = OutputWriter(net, output_path=None)            # keep results in memory, write them below
    ow.log_variable("res_ext_grid", "p_mw")
    ow.log_variable("res_ext_grid", "q_mvar")
    ow.log_variable("res_bus", "vm_pu", index=net.load.bus.unique())   # only buses with meters
    run_timeseries(net, time_steps=range(len(p_ts)))

    # one file per variable: ts/res_ext_grid/p_mw.parquet, ts/res_bus/vm_pu.parquet, ...
    for key, df in ow.output.items():
        if "." not in key:                              # skip pandapower's "Parameters" table
            continue
        table, var = key.split(".", 1)
        (ts_dir / table).mkdir(parents=True, exist_ok=True)
        df.rename(columns=str).to_parquet(ts_dir / table / f"{var}.parquet")

    p_slack = ow.output["res_ext_grid.p_mw"].sum(axis=1)
    loss = p_slack.to_numpy() - p.sum(axis=1).to_numpy()
    info.update(p_slack_peak_mw=round(p_slack.max(), 4),
                loss_share_pct=round(100 * loss.sum() / p.sum().sum(), 2))
    print(f"    slack P peak {info['p_slack_peak_mw']:.3f} MW, "
          f"losses {info['loss_share_pct']:.2f} % of energy")
    return info





# Utils for 04_build_dataset.py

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


def read_ts(folder, table, var):
    """One result table of the power flow (step 3): rows = time steps, columns = elements."""
    return pd.read_parquet(folder / "ts" / table / f"{var}.parquet")


def build_grid(folder):
    bus = pd.read_csv(folder / "bus.csv", index_col=0)
    line = pd.read_csv(folder / "line.csv", index_col=0)
    ext = pd.read_csv(folder / "ext_grid.csv", index_col=0)      # slack = LV busbar = measurement point
    load_bus = pd.read_csv(folder / "load_bus.csv", index_col=0) # bus of each load (meter)
    switch = pd.read_csv(folder / "switch.csv", index_col=0) if (folder / "switch.csv").exists() else None

    if "in_service" in bus:
        bus = bus[bus.in_service.astype(bool)]                    # drops the switched-off MV bus

    slack_bus = int(ext.bus.iloc[0])                              # root of the graph
    bus_pos = {b: i for i, b in enumerate(bus.index)}
    n_bus = len(bus_pos)

    # edges between buses
    edges, attrs = [], []

    def add(a, b, r, x, bsh, imax, kind):
        """Add an edge, but only if both buses are part of the (LV) network."""
        if a in bus_pos and b in bus_pos:
            edges.append((bus_pos[a], bus_pos[b]))
            attrs.append(np.r_[r, x, bsh, imax, onehot(kind)].astype(np.float32))

    # active lines only; `parallel` identical cables act as one edge with the combined values
    for l in line[line.active.astype(bool)].itertuples():
        par = getattr(l, "parallel", 1) or 1
        add(l.from_bus, l.to_bus,
            l.r_ohm_per_km * l.length_km / par,
            l.x_ohm_per_km * l.length_km / par,
            2 * np.pi * FREQ_HZ * l.c_nf_per_km * l.length_km * par * 1e-3,   # µS
            l.max_i_ka * par * getattr(l, "df", 1.0), "line")

    if switch is not None:
        bb = switch[(switch.et == "b") & switch.closed.astype(bool)]
        for s in bb.itertuples():
            add(s.bus, s.element, getattr(s, "z_ohm", 0.0), 0.0, 0.0, 0.0, "switch")

    # keep only what is supplied from the slack
    supplied = reachable(n_bus, edges, bus_pos[slack_bus])
    n_unsupplied = n_bus - len(supplied)

    # load nodes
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

    # static node features
    x = np.zeros((n_nodes, 4), dtype=np.float32)
    x[:n_bus, 0] = 1                                            # is_bus
    x[n_bus:, 1] = 1                                            # is_load
    x[bus_pos[slack_bus], 2] = 1                                # is_slack
    x[:n_bus, 3] = bus.vn_kv.to_numpy()
    x[n_bus:, 3] = [bus.vn_kv[load_bus.bus[l]] for l in loads]

    edge_index = np.array(edges, dtype=np.int64).T                # [2, E]
    edge_attr = np.stack(attrs)
    edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)   # undirected
    edge_attr = np.concatenate([edge_attr, edge_attr])

    # time series: meters
    p = pd.read_parquet(folder / "profiles_p_mw.parquet")
    q = pd.read_parquet(folder / "profiles_q_mvar.parquet")
    cols = [str(l) for l in loads]
    v = read_ts(folder, "res_bus", "vm_pu")[[str(load_bus.bus[l]) for l in loads]].to_numpy()
    y = np.stack([p[cols].to_numpy() * 1000,        # P, MW -> kW
                  q[cols].to_numpy() * 1000,        # Q, Mvar -> kvar
                  v],                               # V, p.u. (no conversion)
                 axis=-1)                           # [T, loads, 3]
    T = len(p)

    mask_file = folder / "observed_mask.parquet"
    if mask_file.exists():
        observed = pd.read_parquet(mask_file)[cols].to_numpy().astype(bool)    # [T, loads]
    else:
        print(f"    {folder.name}: no observed_mask.parquet, treating all values as measured")
        observed = np.ones((T, len(cols)), dtype=bool)

    # time series: substation measurement (slack at the LV busbar)
    # positive = power supplied to the grid = sum of all loads + line losses
    u_p = read_ts(folder, "res_ext_grid", "p_mw").sum(axis=1).to_numpy()
    u_q = read_ts(folder, "res_ext_grid", "q_mvar").sum(axis=1).to_numpy()
    u = np.stack([u_p, u_q], axis=-1) * 1000                                # MW -> kW

    if not (len(u) == len(v) == T):
        raise ValueError(f"length mismatch: profiles {T}, slack {len(u)}, voltage {len(v)} steps "
                         "(old results from step 3, or a different MAX_STEPS?)")
    if np.isnan(v).any() or np.isnan(u).any():
        raise ValueError("NaN in the power-flow results (did the power flow fail for some steps?)")

    ts = pd.DatetimeIndex(p.index).tz_convert("Europe/Zurich")      # local time drives behaviour
    hour = ts.hour + ts.minute / 60
    cal = np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                    np.sin(2 * np.pi * ts.dayofweek / 7), np.cos(2 * np.pi * ts.dayofweek / 7),
                    np.sin(2 * np.pi * ts.dayofyear / 365.25),
                    np.cos(2 * np.pi * ts.dayofyear / 365.25)], axis=-1)

    meters = pd.read_csv(folder / "meter_assignment.csv").set_index("load").meter_id
    info = dict(nodes=n_nodes, buses=n_bus, loads=len(loads), edges=edge_index.shape[1] // 2,
                steps=T, unsupplied_buses=n_unsupplied, dropped_loads=n_dropped_loads,
                gap_share_pct=round(100 * (1 - observed.mean()), 3),
                v_min_pu=round(float(v.min()), 4), v_max_pu=round(float(v.max()), 4))
    return dict(
        x_static=x, edge_index=edge_index, 
        edge_attr=edge_attr,
        load_nodes=np.array(load_nodes, dtype=np.int64),
        slack_node=np.int64(bus_pos[slack_bus]),
        u=u.astype(np.float32), 
        cal=cal.astype(np.float32),
        y=y.astype(np.float32),
        observed=observed,
        timestamps=p.index.astype(str).to_numpy(),
        load_ids=np.array(loads), meter_ids=meters.reindex(loads).astype(str).to_numpy(),
    ), info