# src/results/results_utils.py
"""
Compare trained models on the TEST set, from their run folders (written by train.py).

For each run folder: read config.json and stats.npz, rebuild the model with the same
build_model as train.py, load model.pt, and evaluate it on all test windows (fixed gaps,
the run's eval_window and graph). Errors are in physical units on the hidden values only:
P in kW, Q in kvar, V in % of nominal voltage.

The baselines of src/baselines.py (window, profile, slack, neighbour) are evaluated on the
same test windows, so every model is compared with them on exactly the same hidden values.

    from src.results.results_utils import compare_runs
    compare_runs(["2026-12-12_1900_grinlite-kron-mse_w192", "2026-12-12_1900_gnn-kron_w96"])

Writes to the output folder (default images/):
    results.csv          one row per run: test MAE and RMSE per quantity, the baselines,
                         the gain over the best baseline, settings, seed, parameters
    results_seeds.csv    runs that differ only in the seed, grouped: mean and standard
                         deviation of the test errors, and the number of seeds
    errors_box.png       absolute test errors per quantity (boxplots), models and baselines
    curves_mae.png       training (dashed) and validation (solid) MAE per quantity, per epoch
    curves_val_mae.png   validation MAE (scaled, P, Q and V together), per epoch: the same
                         measure for every run, also for runs trained with --data_loss mse
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                            # works without a screen (cluster)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from config import RUNS_DIR
from src.baselines import (BASELINES, window_baseline, profile_baseline, slack_baseline,
                           neighbour_baseline)
from src.data.setup import grid_splits, make_dataset
from src.model.build import build_model

QUANTITIES = [("p_kw", "P", "kW"), ("q_kvar", "Q", "kvar"), ("v_pct", "V", "% of nominal")]
SETTINGS = ["model", "graph", "data_loss", "gnn_slack", "aggr", "kernel_size", "graph_conv",
            "hidden", "layers", "window", "eval_window"]          # what tells runs apart

# ------------------------------------------------------------------ loading a run

def load_run(folder, device):
    """Config, normalisation, test set and trained model of one run folder."""
    run = RUNS_DIR / folder
    cfg = json.loads((run / "config.json").read_text())
    with np.load(run / "stats.npz") as f:
        stats = {k: f[k] for k in f.files}       # the normalisation the model was trained with

    test_grids = grid_splits(cfg, ("test",))["test"]
    ew = cfg["eval_window"] or cfg["window"]     # test windows as in train.py
    test = make_dataset(cfg, test_grids, "test", ew, stats=stats, fixed_gaps=True)

    s = test[0]
    sizes = dict(in_dim=s.x.shape[-1], static_dim=s.x_static.shape[-1],
                 edge_dim=s.edge_attr.shape[-1], out_dim=s.y.shape[-1])
    model = build_model(cfg, cfg["hidden"], cfg["layers"], sizes).to(device)
    model.load_state_dict(torch.load(run / "model.pt", map_location=device))
    model.eval()
    return cfg, stats, test, model


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def test_errors(model, test, stats, device, batch_size=8):
    """Absolute errors on all hidden test values, in physical units, for the model and the
    baselines. Returns {"model" or baseline name: {quantity: 1-D numpy array}}."""
    y_scale = torch.as_tensor(stats["y_scale"], device=device)
    y_shift = torch.as_tensor(stats["y_shift"], device=device)
    profile_s = (torch.as_tensor(stats["profile"], device=device) - y_shift) / y_scale
    unit = torch.tensor([1.0, 1.0, 100.0], device=device)    # V: p.u. -> % of nominal
    names = ("model",) + BASELINES
    out = {k: {q: [] for q, _, _ in QUANTITIES} for k in names}
    for d in DataLoader(test, batch_size=batch_size):
        d = d.to(device)
        prof = profile_baseline(d, profile_s)
        preds = {"model": model(d),
                 "window": window_baseline(d),
                 "profile": prof,
                 "slack": slack_baseline(d, y_scale, y_shift, prof),
                 "neighbour": neighbour_baseline(d, prof)}
        m = d.target_mask                                     # [N, W] hidden values only
        for k, p in preds.items():
            e = ((p - d.y).abs() * y_scale * unit)[m]         # [n_hidden, 3]
            for i, (q, _, _) in enumerate(QUANTITIES):
                out[k][q].append(e[:, i].cpu().numpy())
    return {k: {q: np.concatenate(v) for q, v in d_.items()} for k, d_ in out.items()}


# ------------------------------------------------------------------ plots
def plot_boxes(labels, model_errors, base_errors, path):
    """One boxplot panel per quantity: absolute test errors per model, then the baselines."""
    fig, ax = plt.subplots(1, 3, figsize=(5 * 3, 4.5))
    for a, (q, name, unit) in zip(ax, QUANTITIES):
        data = [e[q] for e in model_errors] + [base_errors[b][q] for b in BASELINES]
        a.boxplot(data, tick_labels=labels + list(BASELINES), showfliers=False)
        a.set(title=f"Absolute test error, {name}", ylabel=unit)
        a.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_curves(labels, histories, path_mae, path_val):
    """Training (dashed) and validation (solid) MAE per quantity, and the validation MAE."""
    fig, ax = plt.subplots(1, 3, figsize=(5 * 3, 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, h) in enumerate(zip(labels, histories)):
        c = colors[i % len(colors)]
        for a, (q, name, unit) in zip(ax, QUANTITIES):
            a.plot(h["epoch"], h[f"val_mae_{q}"], "o-", color=c, ms=3, label=f"{label} (validation)")
            a.plot(h["epoch"], h[f"train_mae_{q}"], "--", color=c, alpha=0.7, label=f"{label} (training)")
    for a, (q, name, unit) in zip(ax, QUANTITIES):
        a.set(title=f"MAE {name}", xlabel="epoch", ylabel=unit)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path_mae, dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, a = plt.subplots(figsize=(6, 4.5))
    for label, h in zip(labels, histories):
        a.plot(h["epoch"], h["val_MAE"], "o-", ms=3, label=label)
    a.set(title="Validation MAE (scaled, P, Q, V together)", xlabel="epoch", ylabel="MAE (scaled)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path_val, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main entry
def seed_summary(table):
    """Runs that differ only in the seed: mean and standard deviation of the test errors."""
    errors = [f"test_{m}_{q}" for m in ("mae", "rmse") for q, _, _ in QUANTITIES]
    g = table.groupby(SETTINGS, dropna=False)
    out = g[errors].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out.insert(0, "seeds", g.size())
    return out.reset_index()


def unique_labels(names):
    """Run names as plot labels; repeated names get a number."""
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if names.count(n) == 1 else f"{n} ({seen[n]})")
    return out


def compare_runs(folders, out_dir="images", device=None):
    """Evaluate the runs on the test set and write the table and the plots."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folders = list(dict.fromkeys(folders))       # drop repeated folders, keep the order

    rows, model_errors, histories, names, base_errors = [], [], [], [], None
    for folder in folders:
        print(f"\n{folder}")
        try:
            cfg, stats, test, model = load_run(folder, device)
        except (ValueError, FileNotFoundError, KeyError) as e:   # unknown model, missing files
            print(f"  skipped: {e}")
            continue
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  model {cfg['model']}, graph {cfg['graph']}, data loss {cfg['data_loss']}, "
              f"{n_params:,} parameters, {len(test)} test windows")
        err = test_errors(model, test, stats, device)
        base_errors = base_errors or err         # baselines of the first run, for the boxplot
        model_errors.append(err["model"])
        names.append(cfg["name"])
        histories.append(pd.read_csv(RUNS_DIR / folder / "metrics.csv"))

        row = {"run": folder, "name": cfg["name"], **{k: cfg[k] for k in SETTINGS},
               "eval_window": cfg["eval_window"] or cfg["window"], "seed": cfg["seed"],
               "parameters": n_params, "test_windows": len(test)}
        for q, _, _ in QUANTITIES:
            row[f"test_mae_{q}"] = float(err["model"][q].mean())
            row[f"test_rmse_{q}"] = float(np.sqrt((err["model"][q] ** 2).mean()))
            for b in BASELINES:
                row[f"{b}_mae_{q}"] = float(err[b][q].mean())
            best = min(BASELINES, key=lambda b: row[f"{b}_mae_{q}"])
            row[f"best_baseline_{q}"] = best
            row[f"gain_{q}_pct"] = 100 * (1 - row[f"test_mae_{q}"] / row[f"{best}_mae_{q}"])
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        print("no run could be evaluated")
        return None
    labels = unique_labels(names)
    table = pd.DataFrame(rows)
    table.to_csv(out / "results.csv", index=False)
    seeds = seed_summary(table)
    seeds.to_csv(out / "results_seeds.csv", index=False)
    show = ["name", "model", "graph", "data_loss", "parameters"] + \
           [f"test_mae_{q}" for q, _, _ in QUANTITIES] + \
           [f"gain_{q}_pct" for q, _, _ in QUANTITIES]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n", table[show].round(3).to_string(index=False))
        print("\ngain = % lower MAE than the best baseline for that quantity (negative = worse)")
        if (seeds["seeds"] > 1).any():
            cols = ["model", "graph", "data_loss", "seeds"] + \
                   [f"test_mae_{q}_{s}" for q, _, _ in QUANTITIES for s in ("mean", "std")]
            print("\nover seeds (mean, std):\n", seeds[cols].round(3).to_string(index=False))

    if len({(r["eval_window"], r["test_windows"], r["graph"]) for r in rows}) > 1:
        print("\nnote: the runs differ in test windows (eval_window) or graph; the baselines in"
              " errors_box.png are those of the first run, each run's own are in results.csv")
    plot_boxes(labels, model_errors, base_errors, out / "errors_box.png")
    plot_curves(labels, histories, out / "curves_mae.png", out / "curves_val_mae.png")
    print(f"\ntable and plots in {out.resolve()}")
    return table