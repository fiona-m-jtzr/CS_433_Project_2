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

from src.data.pipeline_utils import read_meter, load_all_meters, assign, build_profiles, split_items, _cols, _open_switch_elements, save_grid_physics, process_grid

MAPPING = "size"          # "random" or "size" (largest meters -> largest grid loads)
RUN_TIMESERIES = True
MAX_STEPS = None          # e.g. 96*7 to test on one week first; None = full period

# Period and data quality
START, END = "2023-01-01", "2025-01-01"   # UTC; dataset covers 2023-2024
MIN_COVERAGE = 0.99       # drop meters with less valid data than this in the period
MAX_GAP_STEPS = 4         # interpolate gaps up to this many steps (4 x 15 min = 1 h)
GRID_SPLIT  = {"train": 0.7, "val": 0.15, "test": 0.15}   # share of the grids
METER_SPLIT = {"train": 0.4, "val": 0.3,  "test": 0.3}    # share of the meters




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