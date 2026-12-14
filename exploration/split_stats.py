import json
from pathlib import Path
import numpy as np
import pandas as pd


YEAR_DIR = Path(__file__).resolve().parents[1] / "data" / "year_profiles"
SPLITS = json.loads((Path(__file__).resolve().parents[1] / "data" / "processed" / "splits.json").read_text())["grids"]
PERIODS = {"train": ("2023-01-01", "2024-01-01"), 
           "val": ("2024-01-01", "2024-07-01"),
           "test": ("2024-07-01", "2025-01-01")}

def split_stats(grids, start, end):
    P, Q, K = [], [], []
    for g in grids:
        d = np.load(YEAR_DIR / f'{g}.npz', allow_pickle=True)
        t = pd.to_datetime(d["timestamps"])
        rows = (t >= pd.Timestamp(start, tz="UTC")) & (t < pd.Timestamp(end, tz="UTC"))

        K.append(d["P"].shape[1])
        if not rows.any():
            continue
        obs = d["observed"][rows]
        P.append(d["P"][rows][obs])
        Q.append(d["Q"][rows][obs])

    if not P:
        return {"max loads": max(K)}
    
    P, Q = np.concatenate(P), np.concatenate(Q)
    return {"max loads": max(K), "P mean": P.mean(), "P std": P.std(), "Q mean": Q.mean(), "Q std": Q.std()}



table = pd.DataFrame({s: split_stats(SPLITS[s], *PERIODS[s]) for s in PERIODS}).T
print(table.round(2))