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
    test.json     final test errors of the model and of the baselines
                  (P in kW, Q in kvar, V in % of nominal voltage)
Baselines: "window", "profile", "slack" and "neighbour" from src/baselines.py,
computed once for validation and test (keys <name>_mae_p_kw, ...).
and logs to Weights & Biases (see WANDB), per epoch:
    loss/train, loss/val       data loss on hidden values (--data_loss: MAE or MSE; scaled
                               units, P, Q, V together)
    parts/...                  what the optimiser minimises, as weighted parts that add up
                               to parts/total: data (MAE or MSE), physics (lambda * residual),
                               voltage (lambda_V * residual, if penalty_V > 0),
                               first stage (GRIN_lite), regularisation (if l2_reg > 0)
    val/mae_p_kw, ...          validation MAE per quantity, in physical units (for both losses)
    train/mae_p_kw, ...        the same on the training batches (for train vs val per quantity)
    train/lr, train/lambda, train/lambda_V
the baselines and test results as summary values, and the best model as an artifact.

Learning curve: --max_train_grids n trains on the first n training grids only
(validation and test unchanged), e.g. 9, 18 and all.

Evaluation window: --eval_window n uses windows of n steps (without overlap) for
validation and test, independent of the training window (0 = same as --window).
Use the same value as in train_optuna.py, so the final run is scored like the tuning trials.

Models: --model gnn (message passing only), gru (GRU only), grin_lite (GRU + graph imputation) or 
stgnn (causal temporal convolutions + graph convolutions)

Data loss: --data_loss mae (default; rewards the median) or mse (rewards the mean, which
agrees with the power balance). Early stopping uses the same measure on validation.

Graphs: --graph physical (all buses and cables) or --graph kron (meters + substation,
connected by electrical coupling; see src/data/dataset_kron_reduction.py).
"""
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

from src.data.dataset import GapConfig, fit_stats
from src.data.setup import grid_splits, make_dataset

from src.loss.data_loss import DATA_LOSSES
from src.loss.physics_loss import build_constants

from src.model.build import build_model

from src.evaluation import evaluate
from src.baselines import evaluate_baselines
from src.command_interface import parse_args
from src.training import train_epoch
from src.reporting import plot_curves, baseline_table, finite

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import *

WANDB = dict(
    entity="CS-433",
    project="smart-meter-imputation",
)

CFG = dict(
    # --- run and model ---
    name="no_name",
    model="gnn",            # "gnn" (MP only), "gru" (GRU only), "grin_lite", "stgnn"
    graph="physical",       # "physical" (all buses and cables) or "kron" (meters + substation only)
    gnn_slack="every",      # GNN, GRIN_lite: substation injection "none", "input" or "every"
    aggr="mean",            # GNN: combine neighbour messages by "mean" or "sum"
    kernel_size=3,          # STGNN: width of the causal temporal convolutions, in time steps
    graph_conv="gcn",       # STGNN: graph step "gcn" (normalised average) or "sum" (GraphConv)
    first_stage_weight=1.0, # GRIN_lite: weight of the loss on the first-stage predictions
    hidden=64,
    layers=3,
    # --- data ---
    data_loss="mae",        # data loss on hidden values: "mae" (median) or "mse" (mean)
    use_slack=True,         # substation P, Q as input
    window=96,              # 1 day
    stride=96,              # = window: no overlap
    eval_window=0,          # validation/test windows in steps, no overlap (0 = same as window)
    # --- training ---
    lr=1e-3,
    lr_schedule="cosine",
    lr_min=1e-4,            # cosine: final learning rate
    grad_clip=5.0,          # max gradient norm
    batch_size=4,           # windows (grids) per batch
    workers=0,              # CPU processes preparing batches (use 8 on the cluster)
    epochs=5,
    patience=6,             # stop after this many epochs without improvement
    penalty=0.1,            # weight of the physics loss (lambda)
    penalty_V=0.1,          # weight of the voltage loss (lambda_V; 0 = off)
    penalty_warmup=3,       # epochs over which lambda and lambda_V rise from 0
    l2_reg=1e-4,            # weight of the L2 penalty on the model weights (0 = off)
    # --- grids and periods ---
    max_train_grids=0,      # use only the first n training grids (0 = all); for learning curves
    single_grid="",         # one grid for train, val and test (temporal split only); "" = off
    train=("2023-01-01", "2024-01-01"),
    val=("2024-01-01", "2024-07-01"),
    test=("2024-07-01", "2025-01-01"),
    gaps=asdict(GapConfig()),
    seed=SEED,
)

def main():
    # a SLURM time limit sends SIGTERM: turn it into a normal exit, so the run is closed cleanly
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))

    new, args = parse_args(CFG, wandb=True)
    CFG.update(new)
    if CFG["data_loss"] not in DATA_LOSSES:
        raise ValueError(f"unknown data_loss {CFG['data_loss']!r}: use one of {sorted(DATA_LOSSES)}")
    
    wandb_mode = args["wandb_mode"]

    if wandb_mode:
        os.environ["WANDB_MODE"] = wandb_mode
    print("settings:", json.dumps(CFG, indent=2))
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if os.environ.get("SLURM_JOB_ID") and device.type != "cuda":
        raise RuntimeError("cluster job without a usable GPU: check the PyTorch CUDA build")

    grids = grid_splits(CFG)
    print(f"grids: {len(grids['train'])} train, {len(grids['val'])} validation, {len(grids['test'])} test")
    ew = CFG["eval_window"] or CFG["window"]     # validation/test window (0 = training window)
    train = make_dataset(CFG, grids["train"], "train", CFG["window"], CFG["stride"])
    stats = fit_stats(train)                     # from the training period only
    train.stats = stats
    val = make_dataset(CFG, grids["val"], "val", ew, stats=stats, fixed_gaps=True)
    test = make_dataset(CFG, grids["test"], "test", ew, stats=stats, fixed_gaps=True)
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
        wb.config.update({f"n_{s}_grids": len(g) for s, g in grids.items()})
        wb.config.update({"n_train_windows": len(train)})
        loaders = dict(
            train=DataLoader(train, batch_size=CFG["batch_size"], shuffle=True,
                             num_workers=CFG["workers"], persistent_workers=CFG["workers"] > 0),
            val=DataLoader(val, batch_size=CFG["batch_size"]),
            test=DataLoader(test, batch_size=CFG["batch_size"]),
        )
        y_scale = torch.tensor(stats["y_scale"], device=device)
        y_shift = torch.tensor(stats["y_shift"], device=device)

        # baselines without learning: they do not change during training, compute them once
        base_val = evaluate_baselines(loaders["val"], stats, device)
        wb.summary.update({f"val/{k}": x for k, x in finite(base_val).items()})
        print("validation baselines (MAE on hidden values):\n" + baseline_table(base_val))

        s = train[0]
        sizes = dict(in_dim=s.x.shape[-1], static_dim=s.x_static.shape[-1], edge_dim=s.edge_attr.shape[-1], out_dim=s.y.shape[-1])
        
        model = build_model(CFG, CFG["hidden"], CFG["layers"], sizes).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"model: {n_params:,} parameters")
        wb.config.update({"n_params": n_params})

        opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
        if CFG["lr_schedule"] == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"], eta_min=CFG["lr_min"])
        else:
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

        loss_fn = DATA_LOSSES[CFG["data_loss"]]
        score_key = "val_MSE" if CFG["data_loss"] == "mse" else "val_MAE"   # same measure as training
        first_stage_weight = CFG["first_stage_weight"] if CFG["model"] == "grin_lite" else 0.0
        best, wait, history = float("inf"), 0, []
        for epoch in range(1, CFG["epochs"] + 1):
            warmup = min(1.0, epoch / max(CFG["penalty_warmup"], 1))
            lam = CFG["penalty"] * warmup
            lam_V = CFG["penalty_V"] * warmup
            lr_used = opt.param_groups[0]["lr"]  # learning rate of THIS epoch
            t0 = time.time()
            tr = train_epoch(model, loaders["train"], opt, device, consts, y_scale, y_shift,
                             loss_fn, lam, lam_V, l2_reg=CFG["l2_reg"], grad_clip=CFG["grad_clip"],
                             first_stage_weight=first_stage_weight)

            v = evaluate(model, loaders["val"], y_scale, device)
            score = v[score_key]                   # val_MAE or val_MSE: the same measure as the training loss
            if CFG["lr_schedule"] == "cosine":
                sched.step()                         # fixed schedule, once per epoch
            elif np.isfinite(score):
                sched.step(score)
            history.append({
                "epoch": epoch, "train_loss": tr["data"], "val_score": score,
                "val_MAE": v["val_MAE"], "val_MSE": v["val_MSE"],
                # validation results; the MAE per quantity gets the prefix val_ (like train_ below)
                **{f"val_{k}": v[k] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct")},
                **{f"train_{k}": tr[k] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct")},
                # weighted parts of the training loss: they add up to part_total
                "part_total": tr["total"],
                "part_data": tr["data"],
                "part_phys": lam * tr["phys"],
                "part_first": first_stage_weight * tr["first"],
                "part_volt": lam_V * tr["volt"],
                "part_reg": tr["reg"],
                # unweighted values, for reference
                "train_phys": tr["phys"], "train_volt": tr["volt"], "train_first": tr["first"],
                "lr": lr_used, "lambda": lam, "lambda_V": lam_V,
                "seconds": round(time.time() - t0),
            })
            
            h = history[-1]
            log = {
                "epoch": epoch,
                "loss/train": h["train_loss"], "loss/val": h["val_score"],
                "parts/total": h["part_total"], "parts/data": h["part_data"],
                "parts/physics": h["part_phys"],
                **{f"val/{k}": h[f"val_{k}"] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct")},
                **{f"train/{k}": h[f"train_{k}"] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct")},
                "train/lr": h["lr"], "train/lambda": h["lambda"], "train/lambda_V": h["lambda_V"],
                # one chart with both curves, redrawn with all epochs so far
                "charts/train_vs_val": wandb.plot.line_series(
                    xs=[e["epoch"] for e in history],
                    ys=[[e["train_loss"] for e in history], [e["val_score"] for e in history]],
                    keys=["training", "validation"],
                    title=f"Data loss ({CFG['data_loss'].upper()}) on hidden values (scaled): training vs validation",
                    xname="epoch"),
            }
            parts = [("part_total", "total"), ("part_data", f"data ({CFG['data_loss'].upper()})"),
                     ("part_phys", "physics (λ · residual)")]
            if CFG["penalty_V"] > 0:
                log["parts/voltage"] = h["part_volt"]
                parts.append(("part_volt", "voltage (λ_V · residual)"))
            if CFG["model"] == "grin_lite":
                log["parts/first_stage"] = h["part_first"]
                parts.append(("part_first", "first stage (GRIN_lite)"))
            if CFG["l2_reg"] > 0:
                log["parts/regularisation"] = h["part_reg"]
                parts.append(("part_reg", "L2 regularisation"))
            log["charts/loss_parts"] = wandb.plot.line_series(
                xs=[e["epoch"] for e in history],
                ys=[[e[k] for e in history] for k, _ in parts],
                keys=[label for _, label in parts],
                title="Training loss and its parts (weighted, they add up to the total)",
                xname="epoch")
            plot_curves(history, run / "curves.png", run.name, base_val)   # local file, updated every epoch
            wandb.log(log)
            pd.DataFrame(history).to_csv(run / "metrics.csv", index=False)
            print(f"epoch {epoch:3d}  train {h['train_loss']:.4f}  val {h['val_score']:.4f}  "
                  f"val MAE P {v['mae_p_kw']:.3f} kW (slack {base_val['slack_mae_p_kw']:.3f})  "
                  f"Q {v['mae_q_kvar']:.3f} kvar (slack {base_val['slack_mae_q_kvar']:.3f})  "
                  f"V {v['mae_v_pct']:.3f} % (neighbour {base_val['neighbour_mae_v_pct']:.3f})  "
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
        png = plot_curves(history, run / "curves.png", run.name, base_val)
        if png:
            wb.log({"charts/curves": wandb.Image(str(png))})

        model.load_state_dict(torch.load(run / "model.pt", map_location=device))
        t = evaluate(model, loaders["test"], y_scale, device)
        t.update(evaluate_baselines(loaders["test"], stats, device))   # profile_..., slack_..., neighbour_...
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

        print(f"\nTEST  MAE P {t['mae_p_kw']:.3f} kW, Q {t['mae_q_kvar']:.3f} kvar, "
              f"V {t['mae_v_pct']:.3f} %")
        print("test baselines:\n" + baseline_table(t))
        print(f"results in {run}")

    except BaseException:
        wb.finish(exit_code=1)                   # mark the run as failed on W&B
        raise                                    # and still show the error
    else:
        wb.finish()


if __name__ == "__main__":
    main()