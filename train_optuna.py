"""
Hyperparameter search with Optuna for the imputation models of train.py.

Each trial trains one model with hyperparameters proposed by Optuna (TPE sampler) and
returns its BEST validation error (val_MAE or val_MSE, depending on --data_loss; scaled,
P, Q and V together), as train.py's
early stopping would keep it. Trials that are clearly worse than the median of earlier
trials at the same epoch are stopped early (median pruning). The test set is not used.

    python train_optuna.py                           # settings from CFG below
    python train_optuna.py --model grin_lite --graph kron --n_trials 40 --workers 8
    python train_optuna.py --help                    # all options

Use a separate --study_name for each --data_loss: MAE and MSE scores cannot be compared.

The search ranges are set per model in RANGES below (edit them there): the ranges of the
chosen --model are used. Everything else can also be given on the command line.

The length of the TRAINING windows is tuned too (L_window), always without overlap
(stride = window). The
validation windows are the same for every trial (eval_window), so that all trials are
scored on exactly the same hidden values: with a different window, the fixed gaps (and
the whole-window gaps in particular) would change, and the scores would not be comparable.

The study is stored in an SQLite file (CFG["storage"]), so a stopped job can be resumed
by starting it again with the same study_name.

Writes runs/<date>_<name>/:
    trials.csv        all trials: hyperparameters, best validation error, state
    best_config.json  settings of the best trial
    best_command.txt  the matching train.py options, to train the final model on all
                      training grids and evaluate it on the test set
"""

import json
import os
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime

import numpy as np
import optuna
import torch
from torch_geometric.loader import DataLoader

from config import PRO_DIR, RUNS_DIR, SEED

from src.data.dataset import GapConfig, ImputationDataset, fit_stats
from src.data.dataset_kron_reduction import KronImputationDataset

from src.loss.data_loss import DATA_LOSSES
from src.loss.combined_loss import combined_loss
from src.loss.physics_loss import build_constants
from src.loss.regularisation import l2_penalty

from src.evaluation import evaluate
from src.baselines import evaluate_baselines
from src.command_interface import parse_args, between
from src.model.build import build_model

CFG = dict(
    # --- run and model ---
    name="tune-gnn",
    model="gnn",            # "gnn" (MP only), "gru" (GRU only), "grin_lite", "stgnn"
    graph="physical",       # "physical" (all buses and cables) or "kron" (meters + substation only)
    k_neighbours=8,         # kron: electrically closest meters per meter
    gnn_slack="every",      # GNN, GRIN-lite: substation injection "none", "input" or "every"
    kernel_size=3,          # STGNN: width of the causal temporal convolutions (tuned for stgnn)
    first_stage_weight=1.0, # GRIN-lite: weight of the loss on the first-stage predictions
    # --- data ---
    data_loss="mae",        # data loss on hidden values: "mae" (median) or "mse" (mean)
    use_slack=True,         # substation P, Q as input
    eval_window=288,        # validation windows (3 days), the same for every trial
    # --- training ---
    lr_schedule="cosine",
    lr_min=1e-4,            # cosine: final learning rate
    workers=8,              # CPU processes preparing batches (0 on a laptop)
    epochs=20,              # per trial (also the length of the cosine schedule)
    patience=5,             # early stopping within a trial
    penalty_warmup=3,       # epochs over which lambda and lambda_V rise from 0
    # --- grids and periods ---
    max_train_grids=0,      # training grids used for tuning (0 = all); fewer = faster
    single_grid="",         # one grid for train, val and test (temporal split only); "" = off
    train=("2023-01-01", "2024-01-01"),
    val=("2024-01-01", "2024-07-01"),
    test=("2024-07-01", "2025-01-01"),   # not used for tuning, only passed on to train.py
    gaps=asdict(GapConfig()),
    seed=SEED,
    # --- Optuna ---
    n_trials=30,            # number of trials (in this job)
    study_name="tune-gnn",  # same name + same storage = resume / extend the study
    storage="sqlite:///optuna.db",
)


# ---- search ranges per model (edit here); the ranges of --model are used ----
COMMON_RANGES = dict(
    L_lr=[3e-4, 3e-3],                # log-uniform
    L_grad_clip=[1.0, 5.0],           # fixed (made no difference in the first search)
    L_penalty=[0.01, 0.3],            # log-uniform, weight of the power-balance loss
    L_penalty_V=[0.01, 1.0],          # log-uniform, weight of the voltage loss
)
RANGES = {
    "gnn": dict(                      # spatial GNN: no temporal context
        L_window=[96],                # fixed: the window hardly matters for this model
        L_hidden=[32, 64, 128],
        L_layers=[1, 2, 3],           # MP layers (kron); on the physical graph try [3, 4, 6, 8]
        L_batch_size=[8, 16, 32],
        L_l2_reg=[1e-6, 1e-3],        # higher: this model overfits quickly
    ),
    "gru": dict(                      # GRU only: the window is its only context
        L_window=[96, 192, 288, 672], # 1, 2, 3 or 7 days
        L_hidden=[32, 64, 128],
        L_layers=[1, 2, 3],           # stacked GRU layers
        L_batch_size=[4, 8, 16],
        L_l2_reg=[1e-7, 1e-4],
    ),
    "stgnn": dict(                    # STGNN-DAE (Kuppannagari et al. 2021), causal
        L_window=[96, 192, 288],
        L_hidden=[32, 64, 128],
        L_layers=[1, 2, 3],           # ST blocks
        L_kernel_size=[2, 3, 5, 7],   # causal temporal convolution: 30 min to 1h45 per conv
        L_batch_size=[4, 8, 16],
        L_l2_reg=[1e-7, 1e-4],
    ),
    "grin_lite": dict(               # GRIN with a standard GRU cell
        L_window=[96, 192, 288],
        L_hidden=[32, 64, 128],
        L_layers=[1, 2],              # hops in the spatial decoder (kron); physical: [1, 2, 3, 4]
        L_batch_size=[4, 8, 16],
        L_l2_reg=[1e-7, 1e-4],
    ),
}

def objective(trial, cfg, device, get_train, val, stats, consts, base_val):
    """Mayeul 10/12/2026: train one model with the hyperparameters suggested by Optuna.
    Returns the best validation error of the trial (as early stopping in train.py keeps it)."""
    params = {
        "lr": trial.suggest_float("lr", *cfg["L_lr"], log=True),
        "grad_clip": trial.suggest_float("grad_clip", *cfg["L_grad_clip"], log=True),
        "penalty": trial.suggest_float("penalty", *cfg["L_penalty"], log=True),
        "penalty_V": trial.suggest_float("penalty_V", *cfg["L_penalty_V"], log=True),
        "l2_reg": trial.suggest_float("l2_reg", *cfg["L_l2_reg"], log=True),
        "hidden": trial.suggest_categorical("hidden", cfg["L_hidden"]),
        "layers": trial.suggest_categorical("layers", cfg["L_layers"]),
        "batch_size": trial.suggest_categorical("batch_size", cfg["L_batch_size"]),
        "window": trial.suggest_categorical("window", cfg["L_window"]),
    }
    if "L_kernel_size" in cfg:                       # models with a temporal convolution (stgnn)
        params["kernel_size"] = trial.suggest_categorical("kernel_size", cfg["L_kernel_size"])
    params["stride"] = params["window"]                          # no overlap
    print(f"\n--- trial {trial.number}: {params}")
    train = get_train(params["window"], params["stride"])        # cached per window
    print(f"training windows: {len(train)} (window {params['window']}, stride {params['stride']})")
    torch.manual_seed(cfg["seed"] + trial.number)    # reproducible, but different per trial

    loaders = dict(
        train=DataLoader(train, batch_size=params["batch_size"], shuffle=True,
                         num_workers=cfg["workers"], persistent_workers=cfg["workers"] > 0),
        val=DataLoader(val, batch_size=params["batch_size"]),
    )
    y_scale = torch.tensor(stats["y_scale"], device=device)
    y_shift = torch.tensor(stats["y_shift"], device=device)

    s = train[0]
    sizes = dict(in_dim=s.x.shape[-1], static_dim=s.x_static.shape[-1],
                 edge_dim=s.edge_attr.shape[-1], out_dim=s.y.shape[-1])
    model_cfg = {**cfg, "kernel_size": params.get("kernel_size", cfg["kernel_size"])}
    model = build_model(model_cfg, params["hidden"], params["layers"], sizes).to(device)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")

    opt = torch.optim.Adam(model.parameters(), lr=params["lr"])
    if cfg["lr_schedule"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["lr_min"])
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

    best, wait, best_epoch = float("inf"), 0, 0
    loss_fn = DATA_LOSSES[cfg["data_loss"]]
    score_key = "val_MSE" if cfg["data_loss"] == "mse" else "val_MAE"   # same measure as training
    try:
        for epoch in range(1, cfg["epochs"] + 1):
            warmup = min(1.0, epoch / max(cfg["penalty_warmup"], 1))
            lam, lam_V = params["penalty"] * warmup, params["penalty_V"] * warmup
            model.train()
            t0, total, tot_data, tot_phys, tot_volt, tot_first, tot_reg, batches = time.time(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
            for d in loaders["train"]:
                d = d.to(device)
                if cfg["model"] == "grin_lite":      # GRINLite: first-stage loss too
                    pred, first = model(d, return_all=True)
                    loss, data, phys, volt = combined_loss(pred, d, consts, y_scale, y_shift, lam, lam_V, data_loss=loss_fn)
                    first_loss = loss_fn(first, d.y, d.target_mask)
                    loss = loss + cfg["first_stage_weight"] * first_loss
                    tot_first += first_loss.item()
                else:
                    pred = model(d)
                    loss, data, phys, volt = combined_loss(pred, d, consts, y_scale, y_shift, lam, lam_V, data_loss=loss_fn)
                reg = params["l2_reg"] * l2_penalty(model)              # weighted L2 penalty
                loss = loss + reg
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
                opt.step()
                total += loss.item()
                tot_data += data.item()
                tot_phys += phys.item() if torch.is_tensor(phys) else float(phys)
                tot_volt += volt.item() if torch.is_tensor(volt) else float(volt)
                tot_reg += reg.item()
                batches += 1

            v = evaluate(model, loaders["val"], y_scale, device)
            score = v[score_key]                 # val_MAE or val_MSE: the same measure as the training loss
            if cfg["lr_schedule"] == "cosine":
                sched.step()
            elif np.isfinite(score):
                sched.step(score)

            print(f"epoch {epoch:3d}  train {tot_data / batches:.4f}  val {score:.4f}  "
                  f"val MAE P {v['mae_p_kw']:.3f} kW (slack {base_val['slack_mae_p_kw']:.3f})  "
                  f"Q {v['mae_q_kvar']:.3f} kvar (slack {base_val['slack_mae_q_kvar']:.3f})  "
                  f"V {v['mae_v_pct']:.3f} % (neighbour {base_val['neighbour_mae_v_pct']:.3f})  "
                  f"{round(time.time() - t0)} s  total {total / batches:.4f}  "
                  f"phys {lam * tot_phys / batches:.4f}  volt {lam_V * tot_volt / batches:.4f}  "
                  f"first {cfg['first_stage_weight'] * tot_first / batches:.4f}  reg {tot_reg / batches:.4f}")

            if not np.isfinite(score) or not np.isfinite(total):
                print("diverged (nan/inf), trial stopped")
                raise optuna.TrialPruned()
            if score < best:                     # early stopping, as in train.py
                best, wait, best_epoch = score, 0, epoch
                trial.set_user_attr("best_epoch", best_epoch)
                trial.set_user_attr("val", {k: v[k] for k in ("mae_p_kw", "mae_q_kvar", "mae_v_pct")})
            else:
                wait += 1
                if wait >= cfg["patience"]:
                    print(f"no improvement for {wait} epochs, stopping")
                    break

            # Mayeul 10/12/2026: Optuna stops trials that are clearly worse than the
            # median of earlier trials at the same epoch (compared on the best-so-far score)
            trial.report(best, epoch)
            if trial.should_prune():
                print("pruned (worse than the median of earlier trials)")
                raise optuna.TrialPruned()
    except torch.cuda.OutOfMemoryError:          # e.g. long windows with a large batch
        print("out of GPU memory, trial stopped")
        raise optuna.TrialPruned()
    finally:
        del model, opt                           # free GPU memory before the next trial
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return best                                  # best validation error of this trial


def train_command(best_cfg):
    """train.py options that reproduce the best trial, on all training grids."""
    keys = ["model", "graph", "kernel_size", "k_neighbours", "first_stage_weight", "use_slack", "data_loss",
        "gnn_slack", "window", "stride", "eval_window", "hidden", "layers", "lr", "lr_schedule",
        "lr_min", "grad_clip", "batch_size", "penalty", "penalty_V", "penalty_warmup", "l2_reg"]
    opts = [f"--{k} {best_cfg[k]}" for k in keys]
    if best_cfg.get("single_grid"):
        opts.append(f"--single_grid {best_cfg['single_grid']}")
    opts += [f"--{k} {v}" for k, v in best_cfg["gaps"].items()]     # the same gaps as the tuning
    opts += [f"--{p} {best_cfg[p][0]} {best_cfg[p][1]}" for p in ("train", "val", "test")]
    opts += ["--epochs 40", "--patience 8", "--workers 8", f"--name {best_cfg['name']}-best"]
    return "python train.py " + " ".join(opts)


def main():
    # a SLURM time limit sends SIGTERM: turn it into a normal exit; the study is in the database
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))

    new, _ = parse_args(CFG)
    CFG.update(new)
    if CFG["data_loss"] not in DATA_LOSSES:
        raise ValueError(f"unknown data_loss {CFG['data_loss']!r}: use one of {sorted(DATA_LOSSES)}")
    if CFG["model"] not in RANGES:
        raise ValueError(f"unknown model {CFG['model']!r}: use one of {sorted(RANGES)}")
    CFG.update(COMMON_RANGES)
    CFG.update(RANGES[CFG["model"]])             # the search ranges of this model
    # the physical graph needs more hops to reach other meters than the Kron graph
    PHYSICAL_LAYERS = {"gnn": [3, 4, 6, 8], "grin_lite": [1, 2, 3, 4], "stgnn": [2, 3, 4, 6]}
    if CFG["graph"] == "physical" and CFG["model"] in PHYSICAL_LAYERS:
        CFG["L_layers"] = PHYSICAL_LAYERS[CFG["model"]]
    print("settings:", json.dumps(CFG, indent=2))
    np.random.seed(CFG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if os.environ.get("SLURM_JOB_ID") and device.type != "cuda":
        raise RuntimeError("cluster job without a usable GPU: check the PyTorch CUDA build")

    have = {p.stem for p in PRO_DIR.glob("*.npz")}
    splits = json.loads((PRO_DIR / "splits.json").read_text())["grids"]
    train_grids, val_grids = ([g for g in splits[s] if g in have] for s in ("train", "val"))
    if CFG["max_train_grids"] > 0:               # fewer training grids for faster tuning
        train_grids = train_grids[:CFG["max_train_grids"]]
    if CFG["single_grid"]:                       # one grid, split only by time
        g = CFG["single_grid"]
        if g not in have:
            raise ValueError(f"grid {g!r} has no .npz file in {PRO_DIR}")
        train_grids = val_grids = [g]
    print(f"grids: {len(train_grids)} train, {len(val_grids)} validation (test set not used)")
    for name, gs in (("train", train_grids), ("val", val_grids)):
        if not gs:
            raise ValueError(f"no {name} grids with .npz files in {PRO_DIR}; rerun pipeline steps 3 and 4")

    gaps = GapConfig(**CFG["gaps"])
    common = dict(use_slack=CFG["use_slack"], gaps=gaps, data_dir=PRO_DIR, seed=CFG["seed"])
    if CFG["graph"] == "kron":
        Dataset, extra = KronImputationDataset, dict(k_neighbours=CFG["k_neighbours"])
    else:
        Dataset, extra = ImputationDataset, {}
    steps_train = between(*CFG["train"])

    # normalisation and physics constants do not depend on the window: compute them once
    ref = Dataset(train_grids, steps=steps_train, window=CFG["eval_window"],
                  stride=CFG["eval_window"], **common, **extra)
    stats = fit_stats(ref)                       # from the training period only
    consts = build_constants(ref, device)

    cache = {}
    def get_train(window, stride):
        """Training dataset for one (window, stride), built once and reused by later trials."""
        if (window, stride) not in cache:
            ds = Dataset(train_grids, steps=steps_train, window=window, stride=stride,
                         **common, **extra)
            ds.stats = stats
            cache[(window, stride)] = ds
        return cache[(window, stride)]

    # validation: the same windows and gaps for every trial
    val = Dataset(val_grids, steps=between(*CFG["val"]), window=CFG["eval_window"],
                  stride=CFG["eval_window"], stats=stats, fixed_gaps=True, **common, **extra)
    print(f"validation windows: {len(val)} (window {CFG['eval_window']})")

    base_val = evaluate_baselines(DataLoader(val, batch_size=8), stats, device)
    print("validation baselines:", json.dumps(base_val, indent=2))

    run = RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_{CFG['name']}"
    run.mkdir(parents=True, exist_ok=True)

    # Mayeul 10/12/2026: hyperparameter search
    study = optuna.create_study(
        direction="minimize", study_name=CFG["study_name"], storage=CFG["storage"],
        load_if_exists=True,                     # same name: continue an earlier study
        sampler=optuna.samplers.TPESampler(seed=CFG["seed"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    try:
        study.optimize(lambda trial: objective(trial, CFG, device, get_train, val, stats, consts, base_val),
                n_trials=CFG["n_trials"], n_jobs=1)
    finally:                                     # also after a time limit: save what we have
        study.trials_dataframe().to_csv(run / "trials.csv", index=False)

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        print("no completed trial")
        return
    print(f"\n{len(done)} completed, "
          f"{sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)} pruned")
    print("best parameters:", study.best_params, "(stride = window)")
    print(f"best validation error: {study.best_value:.4f} "
          f"(epoch {study.best_trial.user_attrs.get('best_epoch')}, "
          f"{study.best_trial.user_attrs.get('val')})")

    # Mayeul 10/12/2026: save the best hyperparameters, with all other settings
    best_cfg = {k: v for k, v in CFG.items() if not k.startswith("L_")}
    best_cfg.update(study.best_params)
    best_cfg["stride"] = best_cfg["window"]                  # no overlap
    (run / "best_config.json").write_text(json.dumps(best_cfg, indent=2))
    cmd = train_command(best_cfg)
    (run / "best_command.txt").write_text(cmd + "\n")
    print(f"\nfinal training on all grids:\n  {cmd}\nresults in {run}")


if __name__ == "__main__":
    main()