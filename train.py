"""
Train the imputation GNN on the .npz files from pipeline/04_build_gnn_dataset.py.

    python train.py

Split by time (same grids, different periods):
    train      2023-01-01 .. 2023-11-01   new random gaps every epoch
    validation 2023-11-01 .. 2024-01-01   fixed gaps -> early stopping
(Validation and test are later than training, so the model is always scored
 on a period it has not seen.)

Writes runs/<date>_<name>:
    config.json   all settings of this run
    stats.npz     normalisation (needed to use the model later)
    model.pt      weights of the best epoch (lowest validation error)
    metrics.csv   loss and errors per epoch
    test.json     final test errors of the model and of the baseline, in kW / kvar
"""
import json
import time
import gc
from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from config import PRO_DIR, RUNS_DIR, SEED
from src.data.dataset import GapConfig, ImputationDataset, fit_stats, masked_mae
from src.model.gnn_model import ImputationGNN, GNN_spatial
from src.physics.physics_loss import combined_loss, build_constants

CFG = dict(
    name="GCNConv-no-sched",
    window=96,          # 7 days
    stride=96,          # = window: no overlap
    use_slack=True,         # substation P, Q as input
    hidden=128,
    layers=3,
    dropout=0,
    lr=1e-4,
    batch_size=4,          # Réduit à 4 pour garantir la stabilité mémoire avec le stride de 96
    epochs=200,
    patience=6,             # stop after this many epochs without improvement
    train=("2023-01-01", "2023-11-01"),
    val=("2023-11-01", "2024-01-01"),
    test=("2024-01-01", "2025-01-01"),
    gaps=asdict(GapConfig()),
    seed=SEED,
    penalty=0,                    #### Mayeul 30/11/2026: penalty for lam
    penalty_warmup=3                #### Mayeul 30/11/2026: penalization for physical loss
)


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
    # Memory cleaning
    gc.collect()
    torch.cuda.empty_cache()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    grids = sorted(p.stem for p in PRO_DIR.glob("*.npz"))
    if not grids:
        raise FileNotFoundError(f"No .npz files in {PRO_DIR}; run pipeline/04_build_dataset.py")
    print(f"{len(grids)} grids, device {device}")

    gaps = GapConfig(**CFG["gaps"])
    common = dict(window=CFG["window"], use_slack=CFG["use_slack"], gaps=gaps,
                  data_dir=PRO_DIR, seed=SEED)

    #Train dataset
    train = ImputationDataset(grids, steps=between(*CFG["train"]), stride=CFG["stride"], **common)
    stats = fit_stats(train)                     # from the training period only
    train.stats = stats

    #Validation dataet
    val = ImputationDataset(grids, steps=between(*CFG["val"]), stats=stats,
                            fixed_gaps=True, **common)

    #Test dataset
    test = ImputationDataset(grids, steps=between(*CFG["test"]), stats=stats,
                             fixed_gaps=True, **common)
    print(f"windows: {len(train)} train, {len(val)} validation, {len(test)} test")

    consts = build_constants(train, device)

    run = RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_{CFG["name"]}_w{CFG["window"]}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(CFG, indent=2))
    np.savez(run / "stats.npz", **stats)

    #Data loader creation
    loaders = dict(
        train=DataLoader(train, batch_size=CFG["batch_size"], shuffle=True),
        val=DataLoader(val, batch_size=CFG["batch_size"]),
        test=DataLoader(test, batch_size=CFG["batch_size"]),
    )
    print(len(loaders["train"]))

    #Mayeul 01/12/2026: Probe dataset (to avoid noise due to random mask; here: fixed mask)
    #Can be deleted after validation
    probe = ImputationDataset(grids, steps=between(*CFG["train"]), stats=stats,
                          fixed_gaps=True, stride=96 * 7, **common)
    loaders["probe"] = DataLoader(probe, batch_size=CFG["batch_size"])

    y_scale = torch.tensor(stats["y_scale"], device=device)

    #Model
    model = ImputationGNN(hidden=CFG["hidden"], layers=CFG["layers"], dropout=CFG["dropout"]).to(device)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")

    #Optimizer
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])

    #Scheduler
    #sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)  #### Mayeul 01/12/2026: Possible to uncomment when validation dataset ok
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])

    # Memory cleaning
    gc.collect()
    torch.cuda.empty_cache()

    best, wait, history = float("inf"), 0, []



    #Train loop
    for epoch in range(1, CFG["epochs"] + 1):

        #Penalization computation (with warmup)
        lam = CFG["penalty"] * min(1.0, epoch / max(CFG["penalty_warmup"], 1))      #### Mayeul 30/11/2026: penalty for lam

        model.train()
        t0, total, tot_data, tot_phys, batches = time.time(), 0.0, 0.0, 0.0, 0      #### Mayeul 30/11/2026: added tot_phys
        #Batch train loop
        for d in loaders["train"]:
            d = d.to(device)

            #Prediction
            pred = model(d)

            #MAE_masked + physical loss
            loss, data, phys = combined_loss(pred, d, consts, y_scale, lam)     #### Mayeul 30/11/2026: added, computes total loss

            #Backpropagation
            opt.zero_grad()
            loss.backward()
            #torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # .item() détache la valeur scalaire du graphe PyTorch
            total += loss.item()
            tot_data += data.item()
            tot_phys += float(phys)             #### Mayeul 30/11/2026: added, keeps track of physical loss
            batches += 1

            # Memory cleaning
            del d, pred, loss, data, phys
            if batches % 10 == 0:
                gc.collect()
                torch.cuda.empty_cache()

        #v = evaluate(model, loaders["val"], y_scale, device)   #### Mayeul 01/12/2026: Uncomment when validation dataset ok
        v = evaluate(model, loaders["probe"], y_scale, device)  #### Mayeul 01/12/2026: Delete when validation dataset ok
        score = v["mae_p_kw"] + v["mae_q_kvar"]

        #Scheduler step
        #sched.step(score)      #### Mayeul 01/12/2026: Uncomment when validation dataset ok
        #sched.step()            #### Mayeul 01/12/2026: Delete when validation dataset ok

        # Memory cleaning
        gc.collect()
        torch.cuda.empty_cache()

        #Records
        history.append({"epoch": epoch, "train_loss": total / batches,
                        "train_data": tot_data / batches, "train_phys": tot_phys / batches,
                        "lambda": lam, **v,
                        "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0)})
        pd.DataFrame(history).to_csv(run / "metrics.csv", index=False)
        print(f"epoch {epoch:3d}  train {total / batches:.4f}  "
              f"val MAE P {v["mae_p_kw"]:.3f} kW (baseline {v["base_mae_p_kw"]:.3f})  "
              f"Q {v["mae_q_kvar"]:.3f} kvar (baseline {v["base_mae_q_kvar"]:.3f})  "
              f"{history[-1]["seconds"]} s  "
              f"data {tot_data / batches:.4f}  phys {tot_phys / batches:.4f}  λ {lam:.3f}  ")

        #Save model
        torch.save(model.state_dict(), run / "model.pt")            #### Mayeul 30/11/2026 put in "if" when full dataset
                                                                    #### (otherwise, score, best not defined and does not save model)
        # if score < best:
        #     best, wait = score, 0
        # else:
        #     wait += 1
        #     if wait >= CFG["patience"]:
        #         print(f"no improvement for {wait} epochs, stopping")
        #         break

    #Final statistics
    model.load_state_dict(torch.load(run / "model.pt", map_location=device))
    t = evaluate(model, loaders["test"], y_scale, device)
    (run / "test.json").write_text(json.dumps(t, indent=2))
    print(f"\nTEST  MAE P {t["mae_p_kw"]:.3f} kW (baseline {t["base_mae_p_kw"]:.3f}), "
          f"Q {t["mae_q_kvar"]:.3f} kvar (baseline {t["base_mae_q_kvar"]:.3f})")
    print(f"results in {run}")


if __name__ == "__main__":
    main()