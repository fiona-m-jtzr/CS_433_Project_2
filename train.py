"""
Train the imputation GNN on the .npz files from pipeline/04_build_dataset.py.

    python train.py                                    # defaults from CFG
    python train.py --epochs 40 --batch_size 4 --workers 8 --name main
    python train.py --help                             # all options

Split by grid, meter and time (grids and meters from splits.json):
    train      train grids,  2023-01-01 .. 2023-11-01   new random gaps every epoch
    validation val grids,    2023-11-01 .. 2024-01-01   fixed gaps -> early stopping
    test       test grids,   2024-01-01 .. 2025-01-01   fixed gaps -> final score

Writes runs/<date>_<name>_w<window>/:
    config.json   all settings of this run
    stats.npz     normalisation (needed to use the model later)
    model.pt      weights of the best epoch (lowest validation error)
    metrics.csv   loss and errors per epoch
    test.json     final test errors of the model and of the baseline
                  (P in kW, Q in kvar, V in % of nominal voltage)
and logs to Weights & Biases (see WANDB): one chart with training and validation loss
per epoch, one with the training loss split into data and physics parts, the
validation MAE of P, Q and V, the baselines and test results as summary values,
and the best model as an artifact.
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
from src.data.dataset import GapConfig, ImputationDataset, fit_stats, masked_mae
from src.model.gnn_model import ImputationGNN
from src.model.GRIN import ImputationGRIN
from src.physics.physics_loss import combined_loss, build_constants

WANDB = dict(
    entity="CS-433",
    project="smart-meter-imputation",
)

CFG = dict(
    name="gru-gnn",
    window=96 * 7,          # 7 days
    stride=96 * 7,          # = window: no overlap
    use_slack=True,         # substation P, Q as input
    hidden=64,
    layers=3,
    dropout=0.1,
    lr=1e-3,
    lr_schedule="cosine",
    lr_min=1e-4,            # cosine: final learning rate 
    grad_clip=5.0,          # max gradient norm
    batch_size=4,           # windows (grids) per batch
    workers=0,              # CPU processes preparing batches (use 8 on the cluster)
    epochs=5,
    patience=6,             # stop after this many epochs without improvement
    train=("2023-01-01", "2023-11-01"),
    val=("2023-11-01", "2024-01-01"),
    test=("2024-01-01", "2025-01-01"),
    gaps=asdict(GapConfig()),
    seed=SEED,
    penalty=0.1,            # weight of the physics loss (lambda)
    penalty_warmup=3,       # epochs over which lambda rises from 0 to penalty
    model="gnn",            # "gnn" (GRU + MP layers) or "grin" (unidirectional GRIN)
    kernel_size=2,          # GRIN: hops per time step in the GRU gates
    decoder_order=1,        # GRIN: hops in the spatial decoder
    first_stage_weight=1.0, # GRIN: weight of the loss on the first-stage predictions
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
    print(f"grids: {len(train_grids)} train, {len(val_grids)} validation, {len(test_grids)} test")
    for name, gs in (("train", train_grids), ("val", val_grids), ("test", test_grids)):
        if not gs:
            raise ValueError(f"no {name} grids with .npz files in {PRO_DIR}; rerun pipeline steps 3 and 4")

    gaps = GapConfig(**CFG["gaps"])
    common = dict(window=CFG["window"], stride=CFG["stride"], use_slack=CFG["use_slack"],
                  gaps=gaps, data_dir=PRO_DIR, seed=CFG["seed"])
    train = ImputationDataset(train_grids, steps=between(*CFG["train"]), **common)
    stats = fit_stats(train)                     # from the training period only
    train.stats = stats
    val = ImputationDataset(val_grids, steps=between(*CFG["val"]), stats=stats, fixed_gaps=True, **common)
    test = ImputationDataset(test_grids, steps=between(*CFG["test"]), stats=stats, fixed_gaps=True, **common)
    print(f"windows: {len(train)} train, {len(val)} validation, {len(test)} test")

    consts = build_constants(train, device)

    run = RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_{CFG['name']}_w{CFG['window']}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(CFG, indent=2))
    np.savez(run / "stats.npz", **stats)

    wb = wandb.init(**WANDB, name=run.name, config=CFG, dir=str(run))
    try:
        wb.define_metric("epoch")
        wb.define_metric("epoch/*", step_metric="epoch")
        wb.config.update({"n_train_grids": len(train_grids), "n_val_grids": len(val_grids),
                          "n_test_grids": len(test_grids), "n_train_windows": len(train)})

        loaders = dict(
            train=DataLoader(train, batch_size=CFG["batch_size"], shuffle=True,
                             num_workers=CFG["workers"], persistent_workers=CFG["workers"] > 0),
            val=DataLoader(val, batch_size=CFG["batch_size"]),
            test=DataLoader(test, batch_size=CFG["batch_size"]),
        )
        y_scale = torch.tensor(stats["y_scale"], device=device)

        s = train[0]
        sizes = dict(in_dim=s.x.shape[-1], static_dim=s.x_static.shape[-1], edge_dim=s.edge_attr.shape[-1], out_dim=s.y.shape[-1])
        if CFG["model"] == "grin":
            model = ImputationGRIN(hidden=CFG["hidden"], layers=CFG["layers"], dropout=CFG["dropout"],
                                   kernel_size=CFG["kernel_size"], decoder_order=CFG["decoder_order"],
                                   **sizes).to(device)
        else:
            model = ImputationGNN(hidden=CFG["hidden"], layers=CFG["layers"], dropout=CFG["dropout"],
                                  **sizes).to(device)
        print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")

        opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
        if CFG["lr_schedule"] == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"], eta_min=CFG["lr_min"])
        else:
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

        best, wait, history = float("inf"), 0, []
        for epoch in range(1, CFG["epochs"] + 1):
            lam = CFG["penalty"] * min(1.0, epoch / max(CFG["penalty_warmup"], 1))
            model.train()
            t0, total, tot_data, tot_phys, tot_first, batches = time.time(), 0.0, 0.0, 0.0, 0.0, 0
            for d in loaders["train"]:
                d = d.to(device)
                if CFG["model"] == "grin":
                    imp, first = model(d, return_all=True)
                    loss, data, phys = combined_loss(imp, d, consts, y_scale, lam)
                    first_loss = masked_mae(first, d.y, d.target_mask)   # first stage, as in GRIN
                    loss = loss + CFG["first_stage_weight"] * first_loss
                    tot_first += first_loss.item()
                else:
                    loss, data, phys = combined_loss(model(d), d, consts, y_scale, lam)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                opt.step()
                total += loss.item()
                tot_data += data.item()
                tot_phys += phys.item()
                batches += 1

            v = evaluate(model, loaders["val"], y_scale, device)
            score = v["val_MAE"]                 # scaled, P, Q and V together (kW + kvar + % cannot be added)
            if CFG["lr_schedule"] == "cosine":
                sched.step()                         # fixed schedule, once per epoch
            elif np.isfinite(score):
                sched.step(score)   
            history.append({"epoch": epoch, "train_loss": total / batches,
                "train_MAE": tot_data / batches, "train_phys": tot_phys / batches,
                "train_first": tot_first / batches,
                "lambda": lam, **v,
                "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0)})
            if epoch == 1:                       # baselines do not change: report them once
                wb.summary.update({f"val/{k}": v[k]
                                   for k in ("base_mae_p_kw", "base_mae_q_kvar", "base_mae_v_pct")})
            h = history[-1]
            wandb.log({
                "epoch": epoch,
                **{f"epoch/{k}": h[k] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct",
                                "train_phys", "train_first", "lambda", "lr")},
                "loss": wandb.plot.line_series(          # redrawn with all epochs so far
                    xs=[e["epoch"] for e in history],
                    ys=[[e["train_MAE"] for e in history], [e["val_MAE"] for e in history]],
                    keys=["training", "validation"],
                    title="Training and validation loss (masked MAE, scaled)", xname="epoch"),
                "train_loss_parts": wandb.plot.line_series(  # what the optimiser minimises, and its parts
                    xs=[e["epoch"] for e in history],
                    ys=[[e["train_loss"] for e in history],
                        [e["train_MAE"] for e in history],
                        [e["lambda"] * e["train_phys"] for e in history],
                        [CFG["first_stage_weight"] * e["train_first"] for e in history]],
                    keys=["total", "data (MAE)", "physics (λ · residual)", "first stage (GRIN)"],
                    title="Training loss and its parts", xname="epoch"),
            })
            pd.DataFrame(history).to_csv(run / "metrics.csv", index=False)
            print(f"epoch {epoch:3d}  train {total / batches:.4f}  val {v['val_MAE']:.4f}  "
                  f"val MAE P {v['mae_p_kw']:.3f} kW (baseline {v['base_mae_p_kw']:.3f})  "
                  f"Q {v['mae_q_kvar']:.3f} kvar (baseline {v['base_mae_q_kvar']:.3f})  "
                  f"V {v['mae_v_pct']:.3f} % (baseline {v['base_mae_v_pct']:.3f})  "
                  f"{history[-1]['seconds']} s  data {tot_data / batches:.4f}  "
                  f"phys {tot_phys / batches:.4f}  λ {lam:.3f}")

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