"""
Assign smart-meter profiles (measured P, Q) to the loads of 20 pandapower
grids and run a time-series power flow for each grid.

Input
  - METER_DIR: folder written by load_smart_meters.py, i.e. one <meter_id>.csv per
               meter (timestamp_utc, p_kw, q_kvar, ...) plus metadata.csv
               Source: Kaiser et al., EKZ/ETH dataset, doi:10.5281/zenodo.21398769
  - GRID_DIR : folder with grids converted to JSON (pandapower 3)

Output, one folder per grid:
  results/<grid name>/meter_assignment.csv     which meter sits on which load / bus
  results/<grid name>/profiles_p_mw.parquet    P time series per load (MW)
  results/<grid name>/profiles_q_mvar.parquet  Q time series per load (Mvar)
  results/<grid name>/observed_mask.parquet    True = real measurement, False = gap in the original data (filled only for the power flow)
  results/<grid name>/ts/res_bus/vm_pu.parquet      voltage (p.u.) at the meters' buses per step (ML target)
  results/<grid name>/ts/res_ext_grid/p_mw.parquet  slack P per step, 
  results/<grid name>/ts/res_ext_grid/q_mvar.parquet: slack Q (ML input)
  results/<grid name>/bus.csv, line.csv, ...   static grid physics (no P/Q dependence)
plus results/summary.csv with one line per grid.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import json
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from config import METER_DIR, GRID_JSON_DIR as GRID_DIR, SIM_DIR as RESULTS_DIR, SEED

MAPPING = "size"          # "random" or "size" (largest meters -> largest grid loads)
RUN_TIMESERIES = True
MAX_STEPS = None          # e.g. 96*7 to test on one week first; None = full period

# Period and data quality
START, END = "2023-01-01", "2025-01-01"   # UTC; dataset covers 2023-2024
MIN_COVERAGE = 0.99       # drop meters with less valid data than this in the period
MAX_GAP_STEPS = 4         # interpolate gaps up to this many steps (4 x 15 min = 1 h)
GRID_SPLIT  = {"train": 0.7, "val": 0.15, "test": 0.15}   # share of the grids
METER_SPLIT = {"train": 0.4, "val": 0.3,  "test": 0.3}    # share of the meters

# ---------------------------------------------------------------- read meters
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


# ---------------------------------------------------------- assign to nodes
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


# ------------------------------------------------------------ grid physics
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
 
 
# ------------------------------------------------------------ one grid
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
 
 
# ---------------------------------------------------------------------- main

def main():
    only = set(sys.argv[1:])            # e.g. python pipeline/03_smart_meters_to_grids.py <grid name>
    grid_files = sorted(GRID_DIR.glob("*.json"))
    if not grid_files:
        raise FileNotFoundError(f"No .json grids in {GRID_DIR.resolve()}")
    unknown = only - {g.stem for g in grid_files}
    if unknown:
        raise ValueError(f"unknown grid(s): {sorted(unknown)}")
    print(f"{len(grid_files)} grids in {GRID_DIR}" + (f", redoing only {sorted(only)}" if only else ""))

    p_mw, q_mvar, observed = load_all_meters(METER_DIR)   # read the meters only once

    rng = np.random.default_rng(SEED)
    grid_split = split_items([g.stem for g in grid_files], GRID_SPLIT, rng)
    meter_split = split_items(p_mw.columns.to_numpy(), METER_SPLIT, rng)
    split_of = {g: s for s, gs in grid_split.items() for g in gs}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = {"grids": grid_split, "meters": meter_split}
    splits_file = RESULTS_DIR / "splits.json"
    if only and splits_file.exists():
        if json.loads(splits_file.read_text()) != splits:   # partial rerun must match the full run
            raise ValueError("splits differ from the earlier run (different meters, grids or SEED?)")
    else:
        splits_file.write_text(json.dumps(splits, indent=2))
    for s in GRID_SPLIT:
        print(f"{s:5s}: {len(grid_split[s])} grids, {len(meter_split[s])} meters")

    summary = []
    for i, grid_file in enumerate(grid_files):     # i counts ALL grids -> same seed as in the full run
        if only and grid_file.stem not in only:
            continue
        split = split_of[grid_file.stem]
        pool = meter_split[split]
        try:
            info = process_grid(grid_file, p_mw[pool], q_mvar[pool], observed[pool], seed=SEED + i)
            if info:
                info["split"] = split
                summary.append(info)
        except Exception as e:                  # one broken grid should not stop the rest
            print(f"    FAILED: {type(e).__name__}: {e}")
            summary.append({"grid": grid_file.stem, "split": split, "error": f"{type(e).__name__}: {e}"})

    summary_file = RESULTS_DIR / "summary.csv"
    new = pd.DataFrame(summary)
    if only and summary_file.exists():          # replace the redone grids' lines, keep the others
        old = pd.read_csv(summary_file)
        new = pd.concat([old[~old.grid.isin(only)], new], ignore_index=True)
    new.to_csv(summary_file, index=False)
    print(f"\nSummary written to {summary_file}")
 
 
if __name__ == "__main__":
    main()