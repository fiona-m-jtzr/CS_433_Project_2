"""
Overview of the final runs: test MAE of every model variant against the best baseline,
one figure per grid and gap setting. Reads only the files train.py writes into every run
folder (config.json and test.json), so it needs no GPU, no data and no torch.

    python results_overview.py results_collected            # one or more folders to search
    python results_overview.py results_collected --match final- --out images/overview

For every run folder found below the given folders (any depth) with both files:
    grid      config["single_grid"] (or "all grids")
    gaps      "meter" (whole_prob > 0), "block" (block_prob > 0), "points" or "mixed"
    variant   model, graph (not for GRU) and whether the physics losses were used
              (penalty or penalty_V > 0)
Runs that differ only in the seed are averaged (error bar: standard deviation).

Writes to --out (default images/overview):
    summary.csv                  one row per grid, gaps and variant: test MAE per quantity,
                                 best baseline per quantity and the gain over it (%)
    <grid>_<gaps>.png            P, Q, V panels: one bar per variant, the best baseline
                                 as a dashed line (lower is better)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.results.results_utils import gap_type, load_runs, variant_label, summarise, plot_setting

QUANTITIES = [("p_kw", "P", "kW"), ("q_kvar", "Q", "kvar"), ("v_pct", "V", "% of nominal")]
BASELINES = ("window", "profile", "slack", "neighbour")
MODELS = {"gru": "GRU", "gnn": "GNN", "grin_lite": "GRIN-lite", "stgnn": "STGNN"}
COLORS = {"gru": "#257de0", "gnn": "#f47230", "grin_lite": "#00b894", "stgnn": "#f2a600"}
GRAPHS = {"physical": "physical", "kron": "Kron"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="folders to search for run folders")
    ap.add_argument("--match", default="final-", help="only run folders whose name contains this ('' = all)")
    ap.add_argument("--out", default="images/overview")
    a = ap.parse_args()

    runs = load_runs(a.folders, a.match)
    if runs.empty:
        print("no finished runs found")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = summarise(runs)
    table.to_csv(out / "summary.csv", index=False)
    print(f"{len(runs)} runs, {table.groupby(['grid', 'gaps']).ngroups} settings")

    show = ["variant", "seeds"] + [f"mae_{q}" for q, _, _ in QUANTITIES] + \
           [f"gain_{q}_pct" for q, _, _ in QUANTITIES]
    for (grid, gaps), df in table.groupby(["grid", "gaps"], sort=True):
        title = f"{grid}, {gaps} gaps"
        print(f"\n{title}   best baselines: " + ", ".join(
            f"{name} {df[f'best_baseline_{q}'].iloc[0]} {df[f'best_baseline_mae_{q}'].iloc[0]:.3f}"
            for q, name, _ in QUANTITIES))
        with pd.option_context("display.width", 200):
            print(df[show].round(3).to_string(index=False))
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in grid)
        plot_setting(df.reset_index(drop=True), title, out / f"{safe}_{gaps}.png")
    print(f"\ngain = % lower test MAE than the best baseline (negative = worse)\nfiles in {out.resolve()}")


if __name__ == "__main__":
    main()