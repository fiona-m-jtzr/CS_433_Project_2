######################## IMPORTS ########################

import argparse
import json
import os
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from config import PRO_DIR, RUNS_DIR, SEED
from src.data.dataset import GapConfig, ImputationDataset, fit_stats, masked_mae
from src.data.dataset_kron_reduction import KronImputationDataset
from src.model.GNN import GNN
from src.model.gnn_model import ImputationGNN
from src.model.GRIN import ImputationGRIN
from src.physics.physics_loss import combined_loss, build_constants






######################## UTILS COLLECT MODEL DATA ########################


def between(start, end):
    """Step filter: time steps in [start, end), UTC."""
    a, b = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    def f(ts):
        t = pd.to_datetime(ts, utc=True)
        return np.asarray((t >= a) & (t < b))
    return f

def evaluate_models(L_model_path, i_network) :
    
    #Error lists
    L_error_p = []
    L_error_q = []
    L_error_v = []
    L_error_ratio_p = []
    L_error_ratio_q = []
    L_error_ratio_v = []

    #Training loss lists
    L_train_mae_p = []
    L_train_mae_q = []
    L_train_mae_v = []
    L_val_mae = []

    #Model names
    L_model_names = []

    #Number of parameters
    L_num_params = []


    for i in range(len(L_model_path)) :
        model_path = L_model_path[i]


        #Path to run folders
        run = RUNS_DIR / f"{model_path}"

        #Config file
        with open(run / "config.json") as f:
            CFG = json.load(f)

        #Model names
        L_model_names.append(CFG["name"])


        torch.manual_seed(CFG["seed"])
        np.random.seed(CFG["seed"])

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

        have = {p.stem for p in PRO_DIR.glob("*.npz")}
        splits = json.loads((PRO_DIR / "splits.json").read_text())["grids"]
        train_grids, val_grids, test_grids = ([g for g in splits[s] if g in have]
                                            for s in ("train", "val", "test"))
        if CFG["max_train_grids"] > 0:               # learning curve: fewer training grids
            # splits.json lists the grids in random order, so the first n are a random subset,
            # and smaller subsets are contained in larger ones (9 in 18 in 35)
            train_grids = train_grids[:CFG["max_train_grids"]]
        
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
        common = dict(window=CFG["window"], stride=CFG["stride"], use_slack=CFG["use_slack"],
                    gaps=gaps, data_dir=PRO_DIR, seed=CFG["seed"])

        
        if CFG["graph"] == "kron":
            Dataset, extra = KronImputationDataset, dict(k_neighbours=CFG["k_neighbours"])
        else:
            Dataset, extra = ImputationDataset, {}


        train = Dataset(train_grids, steps=between(*CFG["train"]), **common, **extra)
        stats = fit_stats(train)                     # from the training period only
        train.stats = stats
        val = Dataset(val_grids, steps=between(*CFG["val"]), stats=stats, fixed_gaps=True, **common, **extra)
        test = Dataset(test_grids, steps=between(*CFG["test"]), stats=stats, fixed_gaps=True, **common, **extra)
        print(f"windows: {len(train)} train, {len(val)} validation, {len(test)} test")


        s = train[0]
        sizes = dict(in_dim=s.x.shape[-1], static_dim=s.x_static.shape[-1], edge_dim=s.edge_attr.shape[-1], out_dim=s.y.shape[-1])
        if CFG["model"] == "grin":
            model = ImputationGRIN(hidden=CFG["hidden"], layers=CFG["layers"], kernel_size=CFG["kernel_size"], 
                                    decoder_order=CFG["decoder_order"], **sizes).to(device)
        elif CFG["model"] == "gnn":
            model = GNN(hidden=CFG["hidden"], layers=CFG["layers"], **sizes).to(device)
        else:
            model = ImputationGNN(hidden=CFG["hidden"], layers=CFG["layers"], **sizes).to(device)
        print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")

        model.load_state_dict(torch.load(run / "model.pt", map_location=device))


        #Loss functions during training
        df_training = pd.read_csv(run / "metrics.csv")
        L_train_mae_p.append(df_training["mae_p_kw"].to_numpy())
        L_train_mae_q.append(df_training["mae_q_kvar"].to_numpy())
        L_train_mae_v.append(df_training["mae_v_pct"].to_numpy())
        L_val_mae.append(df_training["val_MAE"].to_numpy())

        #Number of parameters
        L_num_params.append(sum(p.numel() for p in model.parameters()))


        #Network retrieval
        network = train[i_network]
        target_mask = network.target_mask

        #Plot error for each output value (in time and space)
        y_pred_network = model(network)
        y_network = network.y

        #Absolute errors
        y_error = (y_network[target_mask] - y_pred_network[target_mask]).abs().detach().numpy()
        y_error_p = y_error[:, 0].reshape(-1)
        y_error_q = y_error[:, 1].reshape(-1)
        y_error_v = y_error[:, 2].reshape(-1)

        #Relative errors
        y_error_ratio = ((y_network[target_mask] - y_pred_network[target_mask])/y_network[target_mask]).abs().detach().numpy()
        y_error_ratio_p = y_error_ratio[:, 0].reshape(-1)
        y_error_ratio_q = y_error_ratio[:, 1].reshape(-1)
        y_error_ratio_v = y_error_ratio[:, 2].reshape(-1)

        #Add absolute errors to lists
        L_error_p.append(y_error_p)
        L_error_q.append(y_error_q)
        L_error_v.append(y_error_v)

        #Add relative errors to lists
        L_error_ratio_p.append(y_error_ratio_p)
        L_error_ratio_q.append(y_error_ratio_q)
        L_error_ratio_v.append(y_error_ratio_v)

    return(L_model_names, L_train_mae_p, L_train_mae_q, L_train_mae_v, L_val_mae, L_num_params, L_error_ratio_p, L_error_ratio_q, L_error_ratio_v)




######################## UTILS DISPLAY ########################

def display_models_train_functions(L_model_path, L_model_names, L_train_mae_p, L_train_mae_q, L_train_mae_v, L_val_mae) :
    
    #MAE P during training
    for i in range(len(L_model_path)) :
        #Display
        plt.plot(L_train_mae_p[i], label=f"{L_model_names[i]}")
    plt.title(f"MAE P, different models")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.legend()
    plt.savefig("images/train_mae_p.png", dpi=300, bbox_inches="tight")
    plt.clf()

    #MAE Q during training
    for i in range(len(L_model_path)) :
        #Display
        plt.plot(L_train_mae_q[i], label=f"{L_model_names[i]}")
    plt.title(f"MAE Q, different models")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.legend()
    plt.savefig("images/train_mae_q.png", dpi=300, bbox_inches="tight")
    plt.clf()

    #MAE V during training
    for i in range(len(L_model_path)) :
        #Display
        plt.plot(L_train_mae_v[i], label=f"{L_model_names[i]}")
    plt.title(f"MAE Q, different models")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.legend()
    plt.savefig("images/train_mae_v.png", dpi=300, bbox_inches="tight")
    plt.clf()

    #Validation MAE
    for i in range(len(L_model_path)) :
        #Display
        plt.plot(L_val_mae[i], label=f"{L_model_names[i]}")
    plt.title(f"MAE Q, different models")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.legend()
    plt.savefig("images/val_mae.png", dpi=300, bbox_inches="tight")
    plt.clf()



def display_models_error_ratio(L_model_path, L_model_names, L_error_ratio_p, L_error_ratio_q, L_error_ratio_v) :
    
    #Residuals
    #Error on p
    for i in range(len(L_model_path)) :
        plt.plot(L_error_ratio_p[i], label=f"{L_model_names[i]}")
    plt.title("Errors on P, flattened indices")
    plt.ylabel("P")
    plt.yscale("log")
    plt.xlabel("Time and graph index")
    plt.legend()
    plt.clf()

    #Error on q
    for i in range(len(L_model_path)) :
        plt.plot(L_error_ratio_q[i], label=f"{L_model_names[i]}")
    plt.title("Errors on Q, flattened indices")
    plt.ylabel("Q")
    plt.yscale("log")
    plt.xlabel("Time and graph index")
    plt.legend()
    plt.clf()

    #Error on v
    for i in range(len(L_model_path)) :
        plt.plot(L_error_ratio_v[i], label=f"{L_model_names[i]}")
    plt.title("Errors on V, flattened indices")
    plt.ylabel("V")
    plt.yscale("log")
    plt.xlabel("Time and graph index")
    plt.legend()
    plt.clf()

    #Boxplot P
    plt.boxplot(L_error_ratio_p, tick_labels=L_model_names)
    plt.yscale("log")
    plt.xlabel("Timestamp index")
    plt.ylabel("P")
    plt.title("|True - predicted| P")
    plt.savefig("images/boxplot_P.png", dpi=300, bbox_inches="tight")
    plt.clf()

    #Boxplot Q
    plt.boxplot(L_error_ratio_q, tick_labels=L_model_names)
    plt.yscale("log")
    plt.xlabel("Timestamp index")
    plt.ylabel("Q")
    plt.title("|True - predicted| Q")
    plt.savefig("images/boxplot_Q.png", dpi=300, bbox_inches="tight")
    plt.clf()

    #Boxplot Q
    plt.boxplot(L_error_ratio_v, tick_labels=L_model_names)
    plt.yscale("log")
    plt.xlabel("Timestamp index")
    plt.ylabel("V")
    plt.title("|True - predicted| V")
    plt.savefig("images/boxplot_V.png", dpi=300, bbox_inches="tight")
    plt.clf()