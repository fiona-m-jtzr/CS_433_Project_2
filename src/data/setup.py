# src/data/setup.py
"""
Choosing grids and building datasets from the settings, the same way for train.py,
train_optuna.py and src/results/results_utils.py.

    grids = grid_splits(cfg)                                
    train = make_dataset(cfg, grids["train"], "train", window=96, stride=96)
    val = make_dataset(cfg, grids["val"], "val", window=96, stats=stats, fixed_gaps=True)
    (no overlap). Validation and test: fixed_gaps=True, so every run sees the same gaps
    (drawn with config.SEED, whatever the run's seed; the seed only changes training).
"""
import json

from config import PRO_DIR, SEED
from src.command_interface import between
from src.data.dataset import GapConfig, ImputationDataset
from src.data.dataset_kron_reduction import KronImputationDataset


def grid_splits(cfg, splits=("train", "val", "test")):
    """Grid names per split, from splits.json (only grids with an .npz file).
    cfg["max_train_grids"] > 0: only the first n training grids (a random subset, since
    splits.json lists them in random order; smaller subsets are contained in larger ones).
    cfg["single_grid"]: that one grid for every split (split only by time)."""
    have = {p.stem for p in PRO_DIR.glob("*.npz")}
    listed = json.loads((PRO_DIR / "splits.json").read_text())["grids"]
    out = {s: [g for g in listed[s] if g in have] for s in splits}
    if cfg["max_train_grids"] > 0 and "train" in out:
        out["train"] = out["train"][:cfg["max_train_grids"]]
    if cfg["single_grid"]:
        if cfg["single_grid"] not in have:
            raise ValueError(f"grid {cfg['single_grid']!r} has no .npz file in {PRO_DIR}")
        out = {s: [cfg["single_grid"]] for s in splits}
    for s, gs in out.items():
        if not gs:
            raise ValueError(f"no {s} grids with .npz files in {PRO_DIR}; rerun pipeline steps 3 and 4")
    return out


def make_dataset(cfg, grids, period, window, stride=None, stats=None, fixed_gaps=False):
    """Dataset of the chosen graph (cfg["graph"]: "physical" or "kron") for the given grids
    and period ("train", "val" or "test": the dates in cfg). stride defaults to window
    (no overlap). Validation and test: fixed_gaps=True, so every run sees the same gaps."""
    Dataset = KronImputationDataset if cfg["graph"] == "kron" else ImputationDataset
    return Dataset(grids, steps=between(*cfg[period]), window=window, stride=stride or window,
                   stats=stats, fixed_gaps=fixed_gaps, use_slack=cfg["use_slack"],
                   gaps=GapConfig(**cfg["gaps"]), data_dir=PRO_DIR, seed=SEED if fixed_gaps else cfg["seed"])