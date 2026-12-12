"""
Train the imputation GNN on the .npz files from pipeline/04_build_dataset.py.

    python train.py                                    # defaults from CFG
    python train.py --epochs 40 --batch_size 4 --workers 8 --name main
    python train.py --help                             # all options

Split by grid, meter and time (grids and meters from splits.json):
    train      train grids,  2023-01-01 .. 2024-01-01   new random gaps every epoch
    validation val grids,    2024-01-01 .. 2024-07-01   fixed gaps -> early stopping
    test       test grids,   2024-07-01 .. 2025-01-01   fixed gaps -> final score
(the same periods as in train_optuna.py)

Writes runs/<date>_<name>_w<window>/:
    config.json   all settings of this run
    stats.npz     normalisation (needed to use the model later)
    model.pt      weights of the best epoch (lowest validation error)
    metrics.csv   loss and errors per epoch
    curves.png    training curves, updated every epoch (uploaded to W&B once, at the end)
    test.json     final test errors of the model and of the baseline
                  (P in kW, Q in kvar, V in % of nominal voltage)
and logs to Weights & Biases (see WANDB), per epoch:
    loss/train, loss/val       masked MAE on hidden values (scaled units, P, Q, V together)
    parts/...                  what the optimiser minimises, as weighted parts that add up
                               to parts/total: data (MAE), physics (lambda * residual),
                               voltage (lambda_V * residual, if penalty_V > 0),
                               first stage (GRIN and GRINLite), regularisation (if l2_reg > 0)
    val/mae_p_kw, ...          validation MAE per quantity, in physical units
    train/mae_p_kw, ...        the same on the training batches (for train vs val per quantity)
    train/lr, train/lambda, train/lambda_V
the baselines and test results as summary values, and the best model as an artifact.

Learning curve: --max_train_grids n trains on the first n training grids only
(validation and test unchanged), e.g. 9, 18 and all.

Evaluation window: --eval_window n uses windows of n steps (without overlap) for
validation and test, independent of the training window (0 = same as --window).
Use the same value as in train_optuna.py, so the final run is scored like the tuning trials.

Models: --model gnn (message passing only), gru (GRU only), gru-gnn (GRU, then message
passing), grin_lite (GRIN with a standard GRU cell) or grin (unidirectional GRIN).

Graphs: --graph physical (all buses and cables) or --graph kron (meters + substation,
connected by electrical coupling; see src/data/dataset_kron_reduction.py).
"""
import argparse
import json
import os
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import wandb
from torch_geometric.loader import DataLoader

from config import PRO_DIR, RUNS_DIR, SEED
from src.data.dataset import GapConfig, ImputationDataset, fit_stats
from src.data.dataset_kron_reduction import KronImputationDataset
from src.model.GNN import GNN
from src.model.GRU import GRU
from src.model.GRIN_lite import GRINLite
from src.model.gnn_model import ImputationGNN
from src.model.GRIN import ImputationGRIN

from src.loss.mae_loss import masked_mae
from src.loss.combined_loss import combined_loss
from src.loss.physics_loss import build_constants

GRIN_LIKE = ("grin", "grin_lite")    # models with a first stage (first-stage loss)

WANDB = dict(
    entity="CS-433",
    project="smart-meter-imputation",
)

CFG = dict(
    name="gnn",
    window=96,          # 1 day
    stride=96,          # = window: no overlap
    eval_window=0,          # validation/test windows in steps, no overlap (0 = same as window)
    use_slack=True,         # substation P, Q as input
    hidden=64,
    layers=3,
    lr=1e-3,
    lr_schedule="cosine",
    lr_min=1e-4,            # cosine: final learning rate 
    grad_clip=5.0,          # max gradient norm
    batch_size=4,           # windows (grids) per batch
    workers=0,              # CPU processes preparing batches (use 8 on the cluster)
    epochs=5,
    patience=6,             # stop after this many epochs without improvement
    train=("2023-01-01", "2024-01-01"),
    val=("2024-01-01", "2024-07-01"),
    test=("2024-07-01", "2025-01-01"),
    gaps=asdict(GapConfig()),
    seed=SEED,
    penalty=0.1,            # weight of the physics loss (lambda)
    penalty_V=0.1,          # weight of the voltage loss (lambda_V; 0 = off)
    penalty_warmup=3,       # epochs over which lambda and lambda_V rise from 0
    model="gnn",            # "gnn" (MP only), "gru" (GRU only), "grin_lite", "grin", "gru-gnn" (GRU + MP)
    kernel_size=2,          # GRIN: hops per time step in the GRU gates
    decoder_order=1,        # GRIN: hops in the spatial decoder
    first_stage_weight=1.0, # GRIN and GRINLite: weight of the loss on the first-stage predictions
    graph="physical",       # "physical" (all buses and cables) or "kron" (meters + substation only)
    k_neighbours=8,         # kron: electrically closest meters per meter
    l2_reg=1e-3,             # weight of the L2 penalty on the model weights (0 = off, as in GRIN)
    max_train_grids=0,      # use only the first n training grids (0 = all); for learning curves
    single_grid="",         # specify one grid topology for train, test, val
    gnn_slack="every",
)


def parse_args(cfg):
    """Command-line options for every setting in CFG, e.g. --epochs 20 --lr 2e-3.
    Anything not given keeps its default from CFG."""
    p = argparse.ArgumentParser(description="Train the imputation GNN")
    for key, default in cfg.items():
        if isinstance(default, bool):              # before int: bool is a kind of int in Python
            p.add_argument(f"--{key}", default=default,
                           type=lambda s: s.lower() in ("1", "true", "yes"))
        elif isinstance(default, (int, float, str)):
            p.add_argument(f"--{key}", type=type(default), default=default)
    for key in ("train", "val", "test"):           # periods: two dates each
        p.add_argument(f"--{key}", nargs=2, metavar=("START", "END"), default=cfg[key])
    for key, default in cfg["gaps"].items():       # gap settings, e.g. --block_max 192
        p.add_argument(f"--{key}", type=type(default), default=default)
    p.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default=None)

    args = vars(p.parse_args())
    new = {k: args[k] for k in cfg if k in args and k != "gaps"}
    new.update({k: tuple(args[k]) for k in ("train", "val", "test")})
    new["gaps"] = {k: args[k] for k in cfg["gaps"]}
    return new, args["wandb_mode"]


def between(start, end):
    """Step filter: time steps in [start, end), UTC."""
    a, b = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    def f(ts):
        t = pd.to_datetime(ts, utc=True)
        return np.asarray((t >= a) & (t < b))
    return f


def mean_baseline(d):
    """Simple reference: every hidden value = the meter's mean of its visible values
    in the same window (P, Q and V). The model has to beat this to be useful.
    x = [P, Q, V, visible, calendar...]"""
    vals, vis = d.x[..., :3], d.x[..., 3:4]
    mean = (vals * vis).sum(1, keepdim=True) / vis.sum(1, keepdim=True).clamp(min=1)
    return mean.expand_as(vals)


@torch.no_grad()
def evaluate(model, loader, y_scale, device):
    """Mean absolute error on hidden values, for model and baseline: P in kW, Q in kvar,
    V in % of nominal voltage. Plus val_MAE: the same error in scaled units, all
    channels together, i.e. the same quantity as the training data loss."""
    model.eval()
    err_m = torch.zeros(3, device=device)
    err_b = torch.zeros(3, device=device)
    err_s = torch.zeros((), device=device)
    n = torch.zeros(3, device=device)
    for d in loader:
        d = d.to(device)
        pred, base = model(d), mean_baseline(d)
        m = d.target_mask.unsqueeze(-1).expand_as(d.y)
        err_m += ((pred - d.y).abs() * y_scale * m).sum((0, 1))
        err_b += ((base - d.y).abs() * y_scale * m).sum((0, 1))
        err_s += ((pred - d.y).abs() * m).sum()
        n += m.sum((0, 1))
    val_MAE = (err_s / n.sum()).item()
    err_m, err_b = (err_m / n).tolist(), (err_b / n).tolist()
    return {"mae_p_kw": err_m[0], "mae_q_kvar": err_m[1], "mae_v_pct": 100 * err_m[2],
            "base_mae_p_kw": err_b[0], "base_mae_q_kvar": err_b[1], "base_mae_v_pct": 100 * err_b[2],
            "val_MAE": val_MAE}


def l2_penalty(model):
    """Sum of squared weights of all weight matrices (not biases, not norm parameters)."""
    return sum(p.pow(2).sum() for p in model.parameters() if p.requires_grad and p.dim() > 1)


def plot_curves(history, path, title):
    """Training curves as one PNG: loss, loss parts, learning rate, and the training and
    validation MAE of P, Q, V against the baseline. Returns the path, or None without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")                    # no screen on the cluster
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    h = pd.DataFrame(history)
    ep = h["epoch"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))

    a = ax[0, 0]
    a.plot(ep, h["train_MAE"], "o-", label="training")
    a.plot(ep, h["val_MAE"], "o-", label="validation")
    a.set(title="Masked MAE on hidden values (scaled)", xlabel="epoch", ylabel="MAE")
    a.legend()

    a = ax[0, 1]
    a.plot(ep, h["part_total"], "k-", lw=2, label="total")
    for key, label in (("part_data", "data (MAE)"), ("part_phys", "physics (λ · residual)"),
                       ("part_volt", "voltage (λ_V · residual)"),
                       ("part_first", "first stage (GRIN)"), ("part_reg", "L2 regularisation")):
        if h[key].abs().sum() > 0:               # leave out parts that are switched off
            a.plot(ep, h[key], "o-", label=label)
    a.set(title="Training loss and its parts", xlabel="epoch", ylabel="loss")
    a.legend()

    a = ax[0, 2]
    a.plot(ep, h["lr"], "o-")
    a.set(title="Learning rate", xlabel="epoch", ylabel="lr", yscale="log")

    for a, key, unit in ((ax[1, 0], "p_kw", "kW"), (ax[1, 1], "q_kvar", "kvar"),
                         (ax[1, 2], "v_pct", "% of nominal")):
        a.plot(ep, h[f"train_mae_{key}"], "o-", label="training")
        a.plot(ep, h[f"val_mae_{key}"], "o-", label="validation")
        a.axhline(h[f"base_mae_{key}"].iloc[0], color="grey", ls="--", label="baseline (validation)")
        a.set(title=f"MAE {key.split('_')[0].upper()}", xlabel="epoch", ylabel=unit)
        a.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def finite(d):
    """Replace inf / nan by None (W&B summaries and metadata are JSON)."""
    return {k: (v if not isinstance(v, float) or np.isfinite(v) else None) for k, v in d.items()}


def main():
    # a SLURM time limit sends SIGTERM: turn it into a normal exit, so the run is closed cleanly
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))

    new, wandb_mode = parse_args(CFG)
    CFG.update(new)
    if wandb_mode:
        os.environ["WANDB_MODE"] = wandb_mode
    print("settings:", json.dumps(CFG, indent=2))
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if os.environ.get("SLURM_JOB_ID") and device.type != "cuda":
        raise RuntimeError("cluster job without a usable GPU: check the PyTorch CUDA build")

    have = {p.stem for p in PRO_DIR.glob("*.npz")}
    splits = json.loads((PRO_DIR / "splits.json").read_text())["grids"]
    train_grids, val_grids, test_grids = ([g for g in splits[s] if g in have]
                                          for s in ("train", "val", "test"))
    if CFG["max_train_grids"] > 0:               # learning curve: fewer training grids
        # splits.json lists the grids in random order, so the first n are a random subset,
        # and smaller subsets are contained in larger ones (9 in 18 in 35)
        train_grids = train_grids[:CFG["max_train_grids"]]
    
    if CFG["single_grid"]:                       # one grid, split only by time
        g = CFG["single_grid"]
        if g not in have:
            raise ValueError(f"grid {g!r} has no .npz file in {PRO_DIR}")
        train_grids = val_grids = test_grids = [g]

    print(f"grids: {len(train_grids)} train, {len(val_grids)} validation, {len(test_grids)} test")

    for name, gs in (("train", train_grids), ("val", val_grids), ("test", test_grids)):
        if not gs:
            raise ValueError(f"no {name} grids with .npz files in {PRO_DIR}; rerun pipeline steps 3 and 4")
    gaps = GapConfig(**CFG["gaps"])
    common = dict(use_slack=CFG["use_slack"], gaps=gaps, data_dir=PRO_DIR, seed=CFG["seed"])
    ew = CFG["eval_window"] or CFG["window"]     # validation/test window (0 = training window)
    if CFG["graph"] == "kron":
        Dataset, extra = KronImputationDataset, dict(k_neighbours=CFG["k_neighbours"])
    else:
        Dataset, extra = ImputationDataset, {}
    train = Dataset(train_grids, steps=between(*CFG["train"]), window=CFG["window"],
                    stride=CFG["stride"], **common, **extra)
    stats = fit_stats(train)                     # from the training period only
    train.stats = stats
    val = Dataset(val_grids, steps=between(*CFG["val"]), window=ew, stride=ew,
                  stats=stats, fixed_gaps=True, **common, **extra)
    test = Dataset(test_grids, steps=between(*CFG["test"]), window=ew, stride=ew,
                   stats=stats, fixed_gaps=True, **common, **extra)
    print(f"windows: {len(train)} train (length {CFG['window']}), "
          f"{len(val)} validation, {len(test)} test (length {ew})")

    consts = build_constants(train, device)

    run = RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_{CFG['name']}_w{CFG['window']}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(CFG, indent=2))
    np.savez(run / "stats.npz", **stats)

    wb = wandb.init(**WANDB, name=run.name, config=CFG, dir=str(run))
    try:
        wb.define_metric("epoch")
        for prefix in ("loss", "parts", "val", "train"):
            wb.define_metric(f"{prefix}/*", step_metric="epoch")
        wb.config.update({"n_train_grids": len(train_grids), "n_val_grids": len(val_grids),
                          "n_test_grids": len(test_grids), "n_train_windows": len(train)})

        loaders = dict(
            train=DataLoader(train, batch_size=CFG["batch_size"], shuffle=True,
                             num_workers=CFG["workers"], persistent_workers=CFG["workers"] > 0),
            val=DataLoader(val, batch_size=CFG["batch_size"]),
            test=DataLoader(test, batch_size=CFG["batch_size"]),
        )
        y_scale = torch.tensor(stats["y_scale"], device=device)
        y_shift = torch.tensor(stats["y_shift"], device=device)

        s = train[0]
        sizes = dict(in_dim=s.x.shape[-1], static_dim=s.x_static.shape[-1], edge_dim=s.edge_attr.shape[-1], out_dim=s.y.shape[-1])
        if CFG["model"] == "grin":
            model = ImputationGRIN(hidden=CFG["hidden"], layers=CFG["layers"], kernel_size=CFG["kernel_size"], 
                                   decoder_order=CFG["decoder_order"], **sizes).to(device)
        elif CFG["model"] == "gnn":                # message passing only (purely spatial)
            model = GNN(hidden=CFG["hidden"], layers=CFG["layers"], slack=CFG["gnn_slack"], **sizes).to(device)
        elif CFG["model"] == "gru":                # GRU only, no message passing (purely temporal)
            model = GRU(hidden=CFG["hidden"], layers=CFG["layers"], **sizes).to(device)
        elif CFG["model"] == "grin_lite":         # GRIN with a standard GRU cell
            model = GRINLite(hidden=CFG["hidden"], layers=CFG["layers"], slack=CFG["gnn_slack"], **sizes).to(device)
        elif CFG["model"] == "gru-gnn":            # GRU, then message passing
            model = ImputationGNN(hidden=CFG["hidden"], layers=CFG["layers"], **sizes).to(device)
        else:
            raise ValueError(f"unknown model {CFG['model']!r}: use 'gnn', 'gru', 'grin_lite', 'grin' or 'gru-gnn'")
        print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")

        opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
        if CFG["lr_schedule"] == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"], eta_min=CFG["lr_min"])
        else:
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

        best, wait, history = float("inf"), 0, []
        for epoch in range(1, CFG["epochs"] + 1):
            warmup = min(1.0, epoch / max(CFG["penalty_warmup"], 1))
            lam = CFG["penalty"] * warmup
            lam_V = CFG["penalty_V"] * warmup
            model.train()
            lr_used = opt.param_groups[0]["lr"]  # learning rate of THIS epoch
            t0, total, tot_data, tot_phys, tot_volt, tot_first, tot_reg, batches = time.time(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
            err_tr = torch.zeros(3, device=device)     # training MAE per quantity, physical units
            n_tr = torch.zeros(3, device=device)
            for d in loaders["train"]:
                d = d.to(device)
                if CFG["model"] in GRIN_LIKE:      # GRIN and GRINLite: first-stage loss too
                    pred, first = model(d, return_all=True)
                    loss, data, phys, volt = combined_loss(pred, d, consts, y_scale, y_shift, lam, lam_V)
                    first_loss = masked_mae(first, d.y, d.target_mask)   # first stage, as in GRIN
                    loss = loss + CFG["first_stage_weight"] * first_loss
                    tot_first += first_loss.item()
                else:
                    pred = model(d)
                    loss, data, phys, volt = combined_loss(pred, d, consts, y_scale, y_shift, lam, lam_V)
                with torch.no_grad():                  # same errors as evaluate(), on the training batch
                    m = d.target_mask.unsqueeze(-1).expand_as(d.y)
                    err_tr += ((pred - d.y).abs() * y_scale * m).sum((0, 1))
                    n_tr += m.sum((0, 1))
                if CFG["l2_reg"] > 0:
                    reg = CFG["l2_reg"] * l2_penalty(model)    # weighted L2 penalty
                    loss = loss + reg
                    tot_reg += reg.item()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                opt.step()
                total += loss.item()
                tot_data += data.item()
                tot_phys += phys.item() if torch.is_tensor(phys) else float(phys)
                tot_volt += volt.item() if torch.is_tensor(volt) else float(volt)         
                batches += 1

            v = evaluate(model, loaders["val"], y_scale, device)
            score = v["val_MAE"]                 # scaled, P, Q and V together (kW + kvar + % cannot be added)
            if CFG["lr_schedule"] == "cosine":
                sched.step()                         # fixed schedule, once per epoch
            elif np.isfinite(score):
                sched.step(score)   
            err_tr = (err_tr / n_tr).tolist()
            history.append({
                "epoch": epoch, "train_MAE": tot_data / batches,
                # validation results; the MAE per quantity gets the prefix val_ (like train_ below)
                **{("val_" + k if k.startswith("mae_") else k): x for k, x in v.items()},
                # training MAE per quantity, in the same units as the validation MAE
                "train_mae_p_kw": err_tr[0], "train_mae_q_kvar": err_tr[1],
                "train_mae_v_pct": 100 * err_tr[2],
                # weighted parts of the training loss: they add up to part_total
                "part_total": total / batches,
                "part_data": tot_data / batches,
                "part_phys": lam * tot_phys / batches,
                "part_first": CFG["first_stage_weight"] * tot_first / batches,
                "part_volt": lam_V * tot_volt / batches,
                "part_reg": tot_reg / batches,
                # unweighted values, for reference
                "train_phys": tot_phys / batches, "train_volt": tot_volt / batches,
                "train_first": tot_first / batches,
                "lambda": lam, "lambda_V": lam_V, "lr": lr_used, "seconds": round(time.time() - t0)})
            if epoch == 1:                       # baselines do not change: report them once
                wb.summary.update({f"val/{k}": v[k]
                                   for k in ("base_mae_p_kw", "base_mae_q_kvar", "base_mae_v_pct")})
            h = history[-1]
            log = {
                "epoch": epoch,
                "loss/train": h["train_MAE"], "loss/val": h["val_MAE"],
                "parts/total": h["part_total"], "parts/data": h["part_data"],
                "parts/physics": h["part_phys"],
                **{f"val/{k}": h[f"val_{k}"] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct")},
                **{f"train/{k}": h[f"train_{k}"] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct")},
                "train/lr": h["lr"], "train/lambda": h["lambda"], "train/lambda_V": h["lambda_V"],
                # one chart with both curves, redrawn with all epochs so far
                "charts/train_vs_val": wandb.plot.line_series(
                    xs=[e["epoch"] for e in history],
                    ys=[[e["train_MAE"] for e in history], [e["val_MAE"] for e in history]],
                    keys=["training", "validation"],
                    title="Masked MAE on hidden values (scaled): training vs validation",
                    xname="epoch"),
            }
            parts = [("part_total", "total"), ("part_data", "data (MAE)"),
                     ("part_phys", "physics (λ · residual)")]
            if CFG["penalty_V"] > 0:
                log["parts/voltage"] = h["part_volt"]
                parts.append(("part_volt", "voltage (λ_V · residual)"))
            if CFG["model"] in GRIN_LIKE:
                log["parts/first_stage"] = h["part_first"]
                parts.append(("part_first", "first stage (GRIN)"))
            if CFG["l2_reg"] > 0:
                log["parts/regularisation"] = h["part_reg"]
                parts.append(("part_reg", "L2 regularisation"))
            log["charts/loss_parts"] = wandb.plot.line_series(
                xs=[e["epoch"] for e in history],
                ys=[[e[k] for e in history] for k, _ in parts],
                keys=[label for _, label in parts],
                title="Training loss and its parts (weighted, they add up to the total)",
                xname="epoch")
            plot_curves(history, run / "curves.png", run.name)   # local file, updated every epoch
            wandb.log(log)
            pd.DataFrame(history).to_csv(run / "metrics.csv", index=False)
            print(f"epoch {epoch:3d}  train {h['train_MAE']:.4f}  val {v['val_MAE']:.4f}  "
                  f"val MAE P {v['mae_p_kw']:.3f} kW (baseline {v['base_mae_p_kw']:.3f})  "
                  f"Q {v['mae_q_kvar']:.3f} kvar (baseline {v['base_mae_q_kvar']:.3f})  "
                  f"V {v['mae_v_pct']:.3f} % (baseline {v['base_mae_v_pct']:.3f})  "
                  f"{h['seconds']} s  total {h['part_total']:.4f}  phys {h['part_phys']:.4f}  "
                  f"volt {h['part_volt']:.4f}  first {h['part_first']:.4f}  reg {h['part_reg']:.4f}  "
                  f"λ {lam:.3f}  λ_V {lam_V:.3f}  lr {h['lr']:.2e}")

            if not np.isfinite(score):
                print("validation error is nan: no validation windows? (MAX_STEPS in step 3?)")
                torch.save(model.state_dict(), run / "model.pt")      # keep something to test
            elif score < best:
                best, wait = score, 0
                torch.save(model.state_dict(), run / "model.pt")      # only the best epoch
            else:
                wait += 1
                if wait >= CFG["patience"]:
                    print(f"no improvement for {wait} epochs, stopping")
                    break

        # final training curves: uploaded once, as a picture for the report
        png = plot_curves(history, run / "curves.png", run.name)
        if png:
            wb.log({"charts/curves": wandb.Image(str(png))})

        model.load_state_dict(torch.load(run / "model.pt", map_location=device))
        t = evaluate(model, loaders["test"], y_scale, device)
        (run / "test.json").write_text(json.dumps(t, indent=2))
        wb.summary.update({f"test/{k}": x for k, x in finite(t).items()})
        if np.isfinite(best):
            wb.summary["best_val_score"] = best

        # upload the best weights, together with what's needed to use them
        art = wandb.Artifact(f"{CFG['name']}-model", type="model", metadata={**CFG, **finite(t)})
        art.add_file(str(run / "model.pt"))
        art.add_file(str(run / "stats.npz"))       # normalisation: needed to use the model later
        art.add_file(str(run / "config.json"))
        art.add_file(str(run / "metrics.csv"))     
        art.add_file(str(run / "test.json"))       
        if (run / "curves.png").exists():          
            art.add_file(str(run / "curves.png"))
        wb.log_artifact(art, aliases=["best"])

        print(f"\nTEST  MAE P {t['mae_p_kw']:.3f} kW (baseline {t['base_mae_p_kw']:.3f}), "
              f"Q {t['mae_q_kvar']:.3f} kvar (baseline {t['base_mae_q_kvar']:.3f}), "
              f"V {t['mae_v_pct']:.3f} % (baseline {t['base_mae_v_pct']:.3f})")
        print(f"results in {run}")

    except BaseException:
        wb.finish(exit_code=1)                   # mark the run as failed on W&B
        raise                                    # and still show the error
    else:
        wb.finish()


if __name__ == "__main__":
    main()