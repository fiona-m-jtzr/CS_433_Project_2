"""
Assign smart-meter profiles to the loads of SEVERAL pandapower grids and run a
time-series power flow for each grid.

Input
  - METER_DIR: folder with one .parquet file per meter (timestamp + kWh per interval)
  - GRID_DIR : folder with grids converted to JSON (pandapower 3)

Output, one folder per grid:
  results/<grid name>/meter_assignment.csv   which meter sits on which load / bus
  results/<grid name>/profiles_p_mw.parquet  the P time series per load (MW)
  results/<grid name>/ts/res_bus/vm_pu.csv   power-flow results (and the other logged variables)
plus results/summary.csv with one line per grid.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries

HERE = Path(__file__).parent
METER_DIR = HERE / "ckw_meters"
GRID_DIR = HERE / "grids_json"
RESULTS_DIR = HERE / "results"
MAPPING = "size"          # "random" or "size" (largest meters -> largest grid loads)
COS_PHI = 0.95            # assumed power factor for reactive power
SEED = 4                  # base seed; each grid gets its own seed derived from it
RUN_TIMESERIES = True
MAX_STEPS = None          # e.g. 96*7 to test on one week first; None = full period


# ---------------------------------------------------------------- read meters
def read_meter(path):
    """Return one meter as a pd.Series of kWh, indexed by timestamp."""
    df = pd.read_parquet(path)
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
    time_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if not time_cols:  # timestamps stored as text: try the column named like time/date
        time_cols = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()]
        df[time_cols[0]] = pd.to_datetime(df[time_cols[0]])
    tcol = time_cols[0]
    vcol = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])][0]
    s = df.set_index(tcol)[vcol].sort_index()
    s = s[~s.index.duplicated()]
    return s.rename(path.stem)


def load_all_meters(folder):
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files in {folder.resolve()}")
    meters = pd.concat([read_meter(f) for f in files], axis=1)

    # keep only the period that all meters cover, fill short gaps (<= 1 h)
    start = max(meters[c].first_valid_index() for c in meters)
    end = min(meters[c].last_valid_index() for c in meters)
    meters = meters.loc[start:end].interpolate(limit=4).fillna(0)

    # kWh per interval -> average MW (works for 15 min or any other interval)
    step_h = meters.index.to_series().diff().median() / pd.Timedelta(hours=1)
    print(f"{len(files)} meters, {len(meters)} steps of {step_h * 60:.0f} min, "
          f"{start} -> {end}")
    return meters / step_h / 1000


# ---------------------------------------------------------- assign to nodes
def assign(net, p_mw, mapping, rng):
    loads = net.load.index.to_numpy()
    files = p_mw.columns.to_numpy()
    if len(loads) <= len(files):
        chosen = rng.choice(files, len(loads), replace=False)
    else:  # more loads than meters: reuse some meters
        chosen = np.concatenate([files, rng.choice(files, len(loads) - len(files))])

    if mapping == "size":
        loads = net.load.p_mw.sort_values().index.to_numpy()
        chosen = np.array(sorted(chosen, key=lambda m: p_mw[m].quantile(0.99)))
    else:
        rng.shuffle(chosen)
    return pd.DataFrame({"load": loads, "bus": net.load.loc[loads, "bus"].values,
                         "meter_file": chosen})


def build_profiles(p_mw, assignment, rng):
    cols, seen = {}, set()
    for row in assignment.itertuples():
        s = p_mw[row.meter_file].to_numpy().copy()
        if row.meter_file in seen:  # reused meter -> shift by whole days
            s = np.roll(s, 96 * int(rng.integers(1, 30)))
        seen.add(row.meter_file)
        cols[row.load] = s
    p = pd.DataFrame(cols, index=p_mw.index)
    q = p * np.tan(np.arccos(COS_PHI))
    return p, q


# ------------------------------------------------------------ one grid
def process_grid(grid_file, p_mw, seed):
    rng = np.random.default_rng(seed)
    out = RESULTS_DIR / grid_file.stem
    out.mkdir(parents=True, exist_ok=True)

    net = pp.from_json(str(grid_file))
    print(f"\n=== {grid_file.stem}: {len(net.bus)} buses, {len(net.line)} lines, "
          f"{len(net.load)} loads")
    if len(net.load) == 0:
        print("    no loads, skipped")
        return None

    assignment = assign(net, p_mw, MAPPING, rng)
    assignment.to_csv(out / "meter_assignment.csv", index=False)

    p, q = build_profiles(p_mw, assignment, rng)
    if MAX_STEPS:
        p, q = p.iloc[:MAX_STEPS], q.iloc[:MAX_STEPS]
    p.rename(columns=str).to_parquet(out / "profiles_p_mw.parquet")

    info = {"grid": grid_file.stem, "buses": len(net.bus), "lines": len(net.line),
            "loads": len(net.load), "meters_reused": int(assignment.meter_file.duplicated().sum()),
            "seed": seed}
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

    ts_dir = out / "ts"
    ow = OutputWriter(net, output_path=str(ts_dir), output_file_type=".csv")
    ow.log_variable("res_bus", "vm_pu")
    ow.log_variable("res_bus", "va_degree")
    ow.log_variable("res_bus", "p_mw")
    ow.log_variable("res_bus", "q_mvar")
    ow.log_variable("res_line", "loading_percent")
    ow.log_variable("res_trafo", "loading_percent")
    run_timeseries(net, time_steps=range(len(p_ts)))

    vm = pd.read_csv(ts_dir / "res_bus" / "vm_pu.csv", sep=";", index_col=0)
    line = pd.read_csv(ts_dir / "res_line" / "loading_percent.csv", sep=";", index_col=0)
    info.update(vm_min=round(vm.min().min(), 4), vm_max=round(vm.max().max(), 4),
                line_loading_max=round(line.max().max(), 1))
    print(f"    voltage {info['vm_min']:.3f}-{info['vm_max']:.3f} p.u., "
          f"max line loading {info['line_loading_max']:.0f} %")
    return info


# ---------------------------------------------------------------------- main
def main():
    grid_files = sorted(GRID_DIR.glob("*.json"))
    if not grid_files:
        raise FileNotFoundError(f"No .json grids in {GRID_DIR.resolve()}")
    print(f"{len(grid_files)} grids in {GRID_DIR}")

    p_mw = load_all_meters(METER_DIR)          # read the meters only once

    summary = []
    for i, grid_file in enumerate(grid_files):
        try:
            info = process_grid(grid_file, p_mw, seed=SEED + i)
            if info:
                summary.append(info)
        except Exception as e:                  # one broken grid should not stop the rest
            print(f"    FAILED: {type(e).__name__}: {e}")
            summary.append({"grid": grid_file.stem, "error": f"{type(e).__name__}: {e}"})

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(f"\nSummary written to {RESULTS_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()