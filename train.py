"""
Train the imputation GNN on the .npz files from pipeline/04_build_gnn_dataset.py.

    python train.py

Split by time (same grids, different periods):
    train      2023-01-01 .. 2023-11-01   new random gaps every epoch
    validation 2023-11-01 .. 2024-01-01   fixed gaps -> early stopping
(Validation and test are later than training, so the model is always scored
 on a period it has not seen.)

Writes runs/<date>_<name>/:
    config.json   all settings of this run
    stats.npz     normalisation (needed to use the model later)
    model.pt      weights of the best epoch (lowest validation error)
    metrics.csv   loss and errors per epoch
    test.json     final test errors of the model and of the baseline, in kW / kvar
"""
import json
import time
from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from config import PRO_DIR, RUNS_DIR, SEED
from src.data.dataset import GapConfig, ImputationDataset, fit_stats, masked_mae
from src.model.gnn_model import ImputationGNN
from src.physics.physics_loss import combined_loss, build_constants

import os
import wandb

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
    batch_size=4,          # windows (grids) per batch
    epochs=5,
    patience=6,             # stop after this many epochs without improvement
    train=("2023-01-01", "2023-11-01"),
    val=("2023-11-01", "2024-01-01"),
    test=("2024-01-01", "2025-01-01"),
    gaps=asdict(GapConfig()),
    seed=SEED,
    penalty=0.1,                    #### Mayeul 30/11/2026: penalty for lam
    penalty_warmup=3                #### Mayeul 30/11/2026: penalization for physical loss
)

import argparse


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
    return lambda ts: np.asarray((pd.to_datetime(ts, utc=True) >= a) & (pd.to_datetime(ts, utc=True) < b))


def mean_baseline(d):
    """Simple reference: every hidden value = the meter's mean of its visible values
    in the same window. The model has to beat this to be useful."""
    vals, vis = d.x[..., :2], d.x[..., 2:3]
    mean = (vals * vis).sum(1, keepdim=True) / vis.sum(1, keepdim=True).clamp(min=1)
    return mean.expand_as(vals)


@torch.no_grad()
def evaluate(model, loader, y_scale, device):
    """Mean absolute error on hidden values in kW / kvar, for model and baseline."""
    model.eval()
    err_m = torch.zeros(2, device=device)
    err_b = torch.zeros(2, device=device)
    n = torch.zeros(2, device=device)
    for d in loader:
        d = d.to(device)
        pred, base = model(d), mean_baseline(d)
        m = d.target_mask.unsqueeze(-1).expand_as(d.y)
        err_m += ((pred - d.y).abs() * y_scale * m).sum((0, 1))
        err_b += ((base - d.y).abs() * y_scale * m).sum((0, 1))
        n += m.sum((0, 1))
    err_m, err_b = (err_m / n).tolist(), (err_b / n).tolist()
    return {"mae_p_kw": err_m[0], "mae_q_kvar": err_m[1],
            "base_mae_p_kw": err_b[0], "base_mae_q_kvar": err_b[1]}


def main():
    new, wandb_mode = parse_args(CFG)
    CFG.update(new)                              
    if wandb_mode:
        os.environ["WANDB_MODE"] = wandb_mode
    print("settings:", json.dumps(CFG, indent=2))
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    have = {p.stem for p in PRO_DIR.glob("*.npz")}
    splits = json.loads((PRO_DIR / "splits.json").read_text())["grids"]
    train_grids, val_grids, test_grids = ([g for g in splits[s] if g in have] for s in ("train", "val", "test"))
    print(f"grids: {len(train_grids)} train, {len(val_grids)} validation, {len(test_grids)} test")

    gaps = GapConfig(**CFG["gaps"])
    common = dict(window=CFG["window"], stride=CFG["stride"], use_slack=CFG["use_slack"], gaps=gaps, data_dir=PRO_DIR, seed=CFG["seed"])
    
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
        wb.define_metric("batch/step")
        wb.define_metric("batch/*", step_metric="batch/step")
        wb.define_metric("epoch")
        wb.define_metric("epoch/*", step_metric="epoch")


        wb.config.update({"n_train_grids": len(train_grids), "n_val_grids": len(val_grids),
                        "n_test_grids": len(test_grids), "n_train_windows": len(train)})

        
        loaders = dict(
            train=DataLoader(train, batch_size=CFG["batch_size"], shuffle=True),
            val=DataLoader(val, batch_size=CFG["batch_size"]),
            test=DataLoader(test, batch_size=CFG["batch_size"]),
        )
        y_scale = torch.tensor(stats["y_scale"], device=device)

        model = ImputationGNN(hidden=CFG["hidden"], layers=CFG["layers"],
                            dropout=CFG["dropout"]).to(device)
        print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")

        wandb.watch(model, log="gradients", log_freq=100)
        
        opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

        best, wait, history, global_step = float("inf"), 0, [], 0
        for epoch in range(1, CFG["epochs"] + 1):
            lam = CFG["penalty"] * min(1.0, epoch / max(CFG["penalty_warmup"], 1))      #### Mayeul 30/11/2026: penalty for physical loss
            model.train()
            t0, total, tot_data, tot_phys, batches = time.time(), 0.0, 0.0, 0.0, 0      #### Mayeul 30/11/2026: added tot_phys
            for d in loaders["train"]:
                d = d.to(device)
                loss, data, phys = combined_loss(model(d), d, consts, y_scale, lam)     #### Mayeul 30/11/2026: added, computes total loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                global_step += 1
                if global_step % 10 == 0:
                    wandb.log({"batch/step": global_step, "batch/loss": loss.item(),
                            "batch/data": data.item(), "batch/phys": phys.item()})
                total += loss.item()
                tot_data += data.item()
                tot_phys += phys.item()             #### Mayeul 30/11/2026: added, keeps track of physical loss
                batches += 1

            v = evaluate(model, loaders["val"], y_scale, device)
            score = v["mae_p_kw"] + v["mae_q_kvar"]
            if np.isfinite(score):
                sched.step(score)
            history.append({"epoch": epoch, "train_loss": total / batches,
                            "train_data": tot_data / batches, "train_phys": tot_phys / batches,
                            "lambda": lam, **v,
                            "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0)})
    
            wandb.log({"epoch": epoch, **{f"epoch/{k}": v for k, v in history[-1].items() if k != "epoch"}})
            
            pd.DataFrame(history).to_csv(run / "metrics.csv", index=False)
            print(f"epoch {epoch:3d}  train {total / batches:.4f}  "
                f"val MAE P {v['mae_p_kw']:.3f} kW (baseline {v['base_mae_p_kw']:.3f})  "
                f"Q {v['mae_q_kvar']:.3f} kvar (baseline {v['base_mae_q_kvar']:.3f})  "
                f"{history[-1]['seconds']} s"
                f" data {tot_data / batches:.4f}  phys {tot_phys / batches:.4f}  λ {lam:.3f}  ")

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
        
        finite = lambda d: {k: (v if not isinstance(v, float) or np.isfinite(v) else None)
                            for k, v in d.items()}
        wb.summary.update({f"test/{k}": v for k, v in finite(t).items()})
        if np.isfinite(best):
            wb.summary["best_val_score"] = best
        art = wandb.Artifact(f"{CFG['name']}-model", type="model", metadata={**CFG, **finite(t)})
        art.add_file(str(run / "model.pt"))
        art.add_file(str(run / "stats.npz"))       # normalisation: needed to use the model later
        art.add_file(str(run / "config.json"))
        wb.log_artifact(art, aliases=["best"])
        
        print(f"\nTEST  MAE P {t['mae_p_kw']:.3f} kW (baseline {t['base_mae_p_kw']:.3f}), "
            f"Q {t['mae_q_kvar']:.3f} kvar (baseline {t['base_mae_q_kvar']:.3f})")
        print(f"results in {run}")
    
    except BaseException:
        wb.finish(exit_code=1)                   # mark the run as failed on W&B
        raise                                    # and still show the error
    else:
        wb.finish() 


if __name__ == "__main__":
    main()





