# src/command_interface.py
"""Command-line interface shared by train.py and train_optuna.py."""
import argparse

import numpy as np
import pandas as pd


def parse_args(cfg, description=None, wandb=False):
    """Command-line options for every setting in cfg, e.g. --epochs 20 --lr 2e-3.
    Anything not given keeps its default from cfg. Search ranges (keys starting with
    L_) are not options: they are edited in the file.
    wandb=True also adds --wandb_mode (online, offline, disabled).
    Returns (new settings for cfg, all parsed options as a dict)."""
    p = argparse.ArgumentParser(description=description)
    for key, default in cfg.items():
        if key.startswith("L_"):
            continue
        if isinstance(default, bool):              # before int: bool is a kind of int in Python
            p.add_argument(f"--{key}", default=default,
                           type=lambda s: s.lower() in ("1", "true", "yes"))
        elif isinstance(default, (int, float, str)):
            p.add_argument(f"--{key}", type=type(default), default=default)
    for key in ("train", "val", "test"):           # periods: two dates each
        p.add_argument(f"--{key}", nargs=2, metavar=("START", "END"), default=cfg[key])
    for key, default in cfg["gaps"].items():       # gap settings, e.g. --block_max 192
        p.add_argument(f"--{key}", type=type(default), default=default)
    if wandb:
        p.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default=None)

    args = vars(p.parse_args())
    new = {k: args[k] for k in cfg if k in args and k != "gaps" and not k.startswith("L_")}
    new.update({k: tuple(args[k]) for k in ("train", "val", "test")})
    new["gaps"] = {k: args[k] for k in cfg["gaps"]}
    return new, args


def between(start, end):
    """Step filter: time steps in [start, end), UTC."""
    a, b = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    def f(ts):
        t = pd.to_datetime(ts, utc=True)
        return np.asarray((t >= a) & (t < b))
    return f