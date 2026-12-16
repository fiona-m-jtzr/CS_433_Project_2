"""
Turn the output of step 3 (03_smart_meters_to_grids.py) into training data.

One graph per grid (topology and impedances do not change over time), with time
series attached. A training sample is (grid, time window).

Nodes
  - one node per bus that is supplied from the slack (LV busbar)
  - one node per load (= smart meter), connected to its bus by an edge of type "load"
    -> predictions are made per meter, even if several meters share a bus
Edges (both directions)
  - active lines, closed bus-bus switches, load connections
  - edge_attr = [r_ohm, x_ohm, b_us, i_max_ka, one-hot type (line, switch, load)]
Node features (static)
  - [is_bus, is_load, is_slack, vn_kv]
Inputs per time step
  - slack P, Q (substation measurement at the LV busbar, incl. losses) -> u[t]   (2 values)
  - calendar features (hour, weekday, day of year, sin/cos)          -> cal[t] (6 values)
Targets per time step
  - P, Q and voltage of every load node, in kW / kvar / p.u.         -> y[t, load, 3]
  - observed[t, load]: True = real measurement, False = gap in the original data

Output: <PRO_DIR>/<grid name>.npz, one file per grid. dataset.py loads them.
"""
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from config import SIM_DIR as RESULTS_DIR, PRO_DIR as OUT_DIR

FREQ_HZ = 50 # constant in Swiss power grids

EDGE_TYPES = ["line", "switch", "load"]

from src.results.results_utils import onehot, reachable, read_ts, build_grid


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
        print(f"{f.name}: {info['nodes']} nodes, {info['edges']} edges, {info['loads']} loads, "
              f"{info['steps']} steps, V {info['v_min_pu']:.3f}..{info['v_max_pu']:.3f} pu{warn}")
    pd.DataFrame(rows).to_csv(OUT_DIR / "grids.csv", index=False)
    shutil.copy(RESULTS_DIR / "splits.json", OUT_DIR / "splits.json")


if __name__ == "__main__":
    main()