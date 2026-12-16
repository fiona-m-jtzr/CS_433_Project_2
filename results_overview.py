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

QUANTITIES = [("p_kw", "P", "kW"), ("q_kvar", "Q", "kvar"), ("v_pct", "V", "% of nominal")]
BASELINES = ("window", "profile", "slack", "neighbour")
MODELS = {"gru": "GRU", "gnn": "GNN", "grin_lite": "GRIN-lite", "stgnn": "STGNN"}
COLORS = {"gru": "#257de0", "gnn": "#f47230", "grin_lite": "#00b894", "stgnn": "#f2a600"}
GRAPHS = {"physical": "physical", "kron": "Kron"}


def gap_type(g):
    if g.get("whole_prob", 0) > 0 and g.get("block_prob", 0) == 0 and g.get("point_rate", 0) == 0:
        return "meter"
    if g.get("block_prob", 0) > 0 and g.get("whole_prob", 0) == 0 and g.get("point_rate", 0) == 0:
        return "block"
    if g.get("point_rate", 0) > 0 and g.get("block_prob", 0) == 0 and g.get("whole_prob", 0) == 0:
        return "points"
    return "mixed"


def load_runs(folders, match):
    rows = []
    for root in folders:
        for cfg_file in sorted(Path(root).rglob("config.json")):
            run = cfg_file.parent
            if match and match not in run.name:
                continue
            if not (run / "test.json").exists():
                print(f"skipped (no test.json, not finished?): {run}")
                continue
            cfg = json.loads(cfg_file.read_text())
            test = json.loads((run / "test.json").read_text())
            physics = cfg.get("penalty", 0) > 0 or cfg.get("penalty_V", 0) > 0
            row = {"run": run.name, "grid": cfg.get("single_grid") or "all grids",
                   "gaps": gap_type(cfg["gaps"]), "model": cfg["model"],
                   "graph": "-" if cfg["model"] == "gru" else cfg["graph"],
                   "physics": physics, "seed": cfg.get("seed"),
                   "data_loss": cfg.get("data_loss")}
            for q, _, _ in QUANTITIES:
                row[f"mae_{q}"] = test[f"mae_{q}"]
                for b in BASELINES:
                    row[f"{b}_mae_{q}"] = test.get(f"{b}_mae_{q}", np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def variant_label(model, graph, physics):
    parts = [MODELS.get(model, model)]
    if graph != "-":
        parts.append(GRAPHS.get(graph, graph))
    parts.append("physics loss" if physics else "no physics loss")
    return " · ".join(parts)


def summarise(runs):
    """Mean (and std over seeds) per grid, gaps and variant, plus the best baseline."""
    keys = ["grid", "gaps", "model", "graph", "physics"]
    mae = [f"mae_{q}" for q, _, _ in QUANTITIES]
    base = [f"{b}_mae_{q}" for b in BASELINES for q, _, _ in QUANTITIES]
    g = runs.groupby(keys, dropna=False)
    out = g[mae + base].mean()
    for c in mae:
        out[c + "_std"] = g[c].std()
    out["seeds"] = g.size()
    out = out.reset_index()
    for q, _, _ in QUANTITIES:
        cols = [f"{b}_mae_{q}" for b in BASELINES]
        best = out[cols].idxmin(axis=1).str.replace(f"_mae_{q}", "", regex=False)
        out[f"best_baseline_{q}"] = best
        out[f"best_baseline_mae_{q}"] = out[cols].min(axis=1)
        out[f"gain_{q}_pct"] = 100 * (1 - out[f"mae_{q}"] / out[f"best_baseline_mae_{q}"])
    order = {m: i for i, m in enumerate(MODELS)}
    out["_m"] = out["model"].map(order).fillna(len(order))
    out["_g"] = out["graph"].map({"-": 0, "physical": 1, "kron": 2}).fillna(3)
    out = out.sort_values(["grid", "gaps", "_m", "_g", "physics"],
                          ascending=[True, True, True, True, False]).drop(columns=["_m", "_g"])
    out.insert(5, "variant", [variant_label(m, gr, p) for m, gr, p in
                              zip(out["model"], out["graph"], out["physics"])])
    return out


def plot_setting(df, title, path):
    """One figure: P, Q, V panels, one horizontal bar per variant, best baseline dashed."""
    n = len(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 1.2 + 0.38 * n), sharey=True)
    y = np.arange(n)[::-1]                                  # first variant at the top
    for ax, (q, name, unit) in zip(axes, QUANTITIES):
        vals = df[f"mae_{q}"].to_numpy()
        err = df[f"mae_{q}_std"].to_numpy()
        err = np.where(np.isfinite(err), err, 0) if (df["seeds"] > 1).any() else None
        for yi, v, m, phys, e in zip(y, vals, df["model"], df["physics"],
                                     err if err is not None else [None] * n):
            ax.barh(yi, v, height=0.62, color=COLORS.get(m, "#888888"),
                    hatch=None if phys else "///", edgecolor="white", linewidth=0.8,
                    xerr=e, error_kw=dict(ecolor="#555555", lw=1, capsize=2))
        bmae = df[f"best_baseline_mae_{q}"].iloc[0]
        bname = df[f"best_baseline_{q}"].iloc[0]
        ax.axvline(bmae, color="#555555", ls="--", lw=1.5)
        ax.text(bmae, n - 0.35, f" {bname} baseline {bmae:.3g}", color="#333333",
                fontsize=8, va="bottom", ha="left")
        ax.set_title(f"{name} — test MAE ({unit})", fontsize=10)
        ax.set_xlim(0, max(vals.max(), bmae) * 1.25)
        ax.set_ylim(-0.6, n + 0.2)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["variant"], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for m, c in COLORS.items() if m in set(df["model"])]
    labels = [MODELS[m] for m in COLORS if m in set(df["model"])]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#555555", hatch="///"))
    labels.append("no physics loss")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(title + "   (lower is better)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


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