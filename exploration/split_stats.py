"""
Statistics of the data splits and of the three investigated grids.

    1. per split (train, val, test): max number of loads in a grid, and mean / std of the
       observed P and Q, over the split's grids and time period (as in train.py)
    2. per investigated grid: number of buses, meters and lines, total line length and
       share of missing smart meter values

The data is read from PRO_DIR and SIM_DIR (config.py): data/processed and
data/simulation, or $PRO_DIR and $SIM_DIR on the cluster.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PRO_DIR, SIM_DIR

SPLITS = json.loads((PRO_DIR / "splits.json").read_text())["grids"]

PERIODS = {"train": ("2023-01-01", "2024-01-01"),
           "val": ("2024-01-01", "2024-07-01"),
           "test": ("2024-07-01", "2025-01-01")}

GRIDS = ["Midlands-Periurban__5749-3_0_10_grid",
         "Midlands-Urban__4082-7_0_5_grid",
         "Alps-Urban__1509-4_0_3_grid"]


def split_stats(grids, start, end):
    """Statistics of one split, over the observed values of its grids in [start, end).

    Args:
        grids: list of grid names in the split
        start, end: strings, first and last (excluded) day of the period, UTC

    Returns:
        dict with the max number of loads in a grid, and mean / std of P in kW and
        Q in kvar (only the max number of loads if there is no data in the period)
    """
    P, Q, K = [], [], []
    for g in grids:
        d = np.load(PRO_DIR / f'{g}.npz', allow_pickle=True)
        t = pd.to_datetime(d["timestamps"])
        rows = (t >= pd.Timestamp(start, tz="UTC")) & (t < pd.Timestamp(end, tz="UTC"))

        K.append(d["y"].shape[1])
        if not rows.any():
            continue
        obs = d["observed"][rows]
        P.append(d["y"][rows, :, 0][obs])
        Q.append(d["y"][rows, :, 1][obs])

    if not P:
        return {"max loads": max(K)}

    P, Q = np.concatenate(P), np.concatenate(Q)
    return {"max loads": max(K), "P mean": P.mean(), "P std": P.std(), "Q mean": Q.mean(), "Q std": Q.std()}



# 1. statistics per split
table = pd.DataFrame({s: split_stats(SPLITS[s], *PERIODS[s]) for s in PERIODS}).T
print(table.round(2))


# 2. overview of the investigated grids
for name in GRIDS:
    g = np.load(PRO_DIR / f"{name}.npz", allow_pickle=True)
    lines = pd.read_csv(SIM_DIR / name / "line.csv")
    print(name,
          "nodes", int(g["x_static"][:, 0].sum()),
          "meters", len(g["load_nodes"]),
          "lines", len(lines),
          "length", round(lines.length_km.sum(), 2),
          "missing", round(100 * (~g["observed"]).mean(), 2))
