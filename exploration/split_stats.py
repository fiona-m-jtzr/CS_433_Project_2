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



table = pd.DataFrame({s: split_stats(SPLITS[s], *PERIODS[s]) for s in PERIODS}).T
print(table.round(2))


for name in GRIDS:
    g = np.load(PRO_DIR / f"{name}.npz", allow_pickle=True)
    lines = pd.read_csv(SIM_DIR / name / "line.csv")
    print(name,
          "nodes", int(g["x_static"][:, 0].sum()), 
          "meters", len(g["load_nodes"]),
          "lines", len(lines),
          "length", round(lines.length_km.sum(), 2),
          "missing", round(100 * (~g["observed"]).mean(), 2))
