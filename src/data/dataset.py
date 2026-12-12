"""
PyTorch Geometric dataset for SPATIO-TEMPORAL IMPUTATION of smart meter data.

One sample = one grid over a time window of W steps (default 96 = 24 h).
For every sample, real measured values are hidden on purpose ("artificial gaps");
the model sees the rest and must reconstruct the hidden values.

Every meter value in a window is in exactly one of three groups:
    real gap      (observed = False)          -> never input, never target
    visible       (observed, not hidden)      -> INPUT
    hidden        (observed, hidden for training)    -> TARGET (loss is computed only here)

A sample (PyG Data object), N = nodes, W = window, E = edges:
    x            [N, W, 10] per node and time step:
                                [P, Q, V, visible, 6 calendar features]
                                meter nodes: own values where visible, else 0
                                slack node : substation P, Q (if use_slack), V = 0, visible = 1
                                bus nodes  : 0, visible = 0
    x_static     [N, 4]     [is_bus, is_meter, is_slack, voltage_kV]
    edge_index   [2, E]
    edge_attr    [E, 7]     R, X, B, I_max (standardised) + edge type one-hot
    y            [N, W, 3]  true P, Q, V (meter nodes; 0 elsewhere)
    target_mask  [N, W]     True = hidden real value -> compute the loss here
                            (P, Q and V are hidden together)
    slot         [W]        time slot of the week, local time: weekday * 96 + quarter hour
                            (0 = Monday 00:00); for the population-profile baseline

Values are divided by scale factors from the TRAINING set (fit_stats). Multiply
predictions by stats["y_scale"] to get kW / kvar back (to_physical). fit_stats also
returns stats["profile"]: the mean P, Q, V of all training meters per time slot of the
week (physical units), used by the baselines in src/baselines.py.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root
from config import PRO_DIR

METER_EDGE = 6               # column of the "meter connection" type in edge_attr
SLOTS = 7 * 96               # time slots per week (15-minute steps)
TIMEZONE = "Europe/Zurich"   # households follow local time


def time_slots(timestamps):
    """Time slot of the week for every time step, in local time:
    weekday * 96 + quarter hour of the day (0 = Monday 00:00 ... 671 = Sunday 23:45)."""
    t = pd.to_datetime(np.asarray(timestamps), utc=True).tz_convert(TIMEZONE)
    return np.asarray(t.dayofweek * 96 + t.hour * 4 + t.minute // 15, dtype=np.int64)


# ------------------------------------------------------------------ artificial gaps
@dataclass
class GapConfig:
    """How values are hidden."""
    point_rate: float = 0.0  # share of values hidden at random single time steps
    block_prob: float = 0.0  # chance per meter of one hidden block in the window
    block_min: int = 0         # shortest block in steps (4 x 15 min = 1 h)
    block_max: int = 0       # longest block in steps (12 h)
    whole_prob: float = 0.5  # chance per meter that its whole window is hidden


def make_gaps(observed, cfg, rng):
    """Boolean [W, L]: which real values to hide."""
    W, L = observed.shape
    hidden = rng.random((W, L)) < cfg.point_rate
    for k in range(L):
        if rng.random() < cfg.whole_prob:
            hidden[:, k] = True
        elif rng.random() < cfg.block_prob:
            n = int(rng.integers(min(cfg.block_min, W), min(cfg.block_max, W) + 1))
            start = int(rng.integers(0, W - n + 1))
            hidden[start:start + n, k] = True
    hidden &= observed                                   # only real values can be targets
    if not hidden.any() and observed.any():              # every sample needs >= 1 target
        t, k = np.argwhere(observed)[rng.integers(observed.sum())]
        hidden[t, k] = True
    return hidden


# ------------------------------------------------------------------------ dataset
class ImputationDataset(Dataset):
    def __init__(self, grids, steps=None, window=96, stride=None, use_slack=True,
                 gaps=None, stats=None, fixed_gaps=False, seed=0, data_dir=PRO_DIR):
        """
        grids      : grid names (file stems in data_dir)
        steps      : function(timestamps) -> boolean array of usable time steps
                     (e.g. year(2023)); a window is used only if ALL its steps are usable
        window     : length W of a sample in time steps (96 = 24 h)
        stride     : steps between the starts of two windows (default W // 2 = 50 % overlap)
        use_slack  : give the substation P, Q to the slack node as input
        gaps       : GapConfig for the artificial gaps
        stats      : scale factors from fit_stats(train_dataset); None = no scaling
        fixed_gaps : True = the same gaps every time a sample is drawn (use for
                     validation/test, so scores are comparable); False = new random
                     gaps every epoch (use for training)
        """
        super().__init__()
        self.W, self.stride = window, stride or max(window // 2, 1)
        self.use_slack, self.gaps = use_slack, gaps or GapConfig()
        self.stats, self.fixed_gaps, self.seed = stats, fixed_gaps, seed
        self.rng = np.random.default_rng(seed)
        self.names = list(grids)

        self.grids, self.step_ok, self.index = [], [], []
        for gi, name in enumerate(self.names):
            with np.load(data_dir / f"{name}.npz", allow_pickle=True) as d:
                g = {k: d[k] for k in d.files}
            if "observed" not in g:
                raise KeyError(f"{name}.npz has no 'observed' mask; rerun build_dataset.py")
            T = len(g["u"])
            g["slot"] = time_slots(g["timestamps"])          # [T] time slot of the week
            ok = np.ones(T, bool) if steps is None else np.asarray(steps(g["timestamps"]), bool)
            # number of usable steps in the window that ENDS at t
            n_ok = np.convolve(ok.astype(int), np.ones(self.W, int), "full")[:T]
            ends = np.flatnonzero(n_ok == self.W)
            if len(ends):
                ends = ends[(ends - ends[0]) % self.stride == 0]
            self.grids.append(g)
            self.step_ok.append(ok)
            self.index += [(gi, int(t)) for t in ends]

    # PyG uses len()/get(); __len__ makes the numpy-only mode work too
    def len(self):
        return len(self.index)

    def __len__(self):
        return len(self.index)

    def sample(self, i):
        """Build sample i as numpy arrays (see module docstring for the layout)."""
        gi, t = self.index[i]
        g, W = self.grids[gi], self.W
        win = slice(t - W + 1, t + 1)
        y = g["y"][win]                                  # [W, L, C]: P, Q (, V)
        obs = g["observed"][win]                         # [W, L]

        rng = np.random.default_rng([self.seed, i]) if self.fixed_gaps else self.rng
        hidden = make_gaps(obs, self.gaps, rng)          # [W, L]  -> targets
        visible = obs & ~hidden                          # [W, L]  -> inputs

        N, ln, C = len(g["x_static"]), g["load_nodes"], y.shape[-1]
        y_scale = self.stats["y_scale"] if self.stats else np.ones(C, np.float32)
        y_shift = self.stats["y_shift"] if self.stats else np.zeros(C, np.float32)
        u_scale = self.stats["u_scale"] if self.stats else np.ones(2, np.float32)

        y_n = (y - y_shift) / y_scale                    
        y_in = np.where(visible[..., None], y_n, 0)      # inputs: hidden -> 0 (P, Q, V)

        values = np.zeros((N, W, 3), np.float32)         # P, Q, V              
        vis = np.zeros((N, W, 1), np.float32)            # visible flag
        values[ln] = y_in.transpose(1, 0, 2)
        vis[ln, :, 0] = visible.T
        if self.use_slack:
            sn = int(g["slack_node"])
            values[sn, :, :2] = g["u"][win] / u_scale    # substation P, Q; V stays 0 as constant -> not important for learning
            vis[sn, :, 0] = 1
        cal = np.broadcast_to(g["cal"][win], (N, W, g["cal"].shape[1]))
        x = np.concatenate([values, vis, cal], axis=-1).astype(np.float32)

        target = np.zeros((N, W, C), np.float32)
        target[ln] = y_n.transpose(1, 0, 2)
        target_mask = np.zeros((N, W), bool)
        target_mask[ln] = hidden.T

        edge_attr = g["edge_attr"].copy()
        if self.stats:
            phys = edge_attr[:, METER_EDGE] == 0             # meter edges stay all-zero
            edge_attr[phys, :4] = (edge_attr[phys, :4] - self.stats["e_mean"]) / self.stats["e_std"] # Normalization of edge features

        return dict(x=x, x_static=g["x_static"], edge_index=g["edge_index"],
            edge_attr=edge_attr, y=target, target_mask=target_mask,
            slack_pq=g["u"][win].astype(np.float32),      # Added slack_pq for the the physical loss
            slot=g["slot"][win],                          # time slot of the week (baselines)
            grid=gi, t_end=t)

    def get(self, i):
        s = self.sample(i)
        return Data(x=torch.from_numpy(s["x"]), x_static=torch.from_numpy(s["x_static"]),
            edge_index=torch.from_numpy(s["edge_index"]),
            edge_attr=torch.from_numpy(s["edge_attr"]),
            y=torch.from_numpy(s["y"]), target_mask=torch.from_numpy(s["target_mask"]),
            slack_pq=torch.from_numpy(s["slack_pq"]),
            slot=torch.from_numpy(s["slot"]),
            grid=s["grid"], t_end=s["t_end"])

    def __getitem__(self, i):
        return self.get(i) if torch is not None else self.sample(i)


# ------------------------------------------------------------------ normalisation
def fit_stats(ds):
    """Scale factors from the TRAINING dataset only (its grids and time steps)."""
    ys, us, es = [], [], []
    for g, ok in zip(ds.grids, ds.step_ok):
        ys.append(g["y"][g["observed"] & ok[:, None]])              # real values only
        us.append(g["u"][ok])
        es.append(g["edge_attr"][g["edge_attr"][:, METER_EDGE] == 0, :4])
    ys, us, es = np.concatenate(ys), np.concatenate(us), np.concatenate(es)
    # P, Q: scaled only, so that 0 kW stays 0; V: also centred
    shift = np.zeros(ys.shape[1], np.float32)
    shift[2:] = ys[:, 2:].mean(0)
    return {"y_scale": (ys.std(0) + 1e-6).astype(np.float32),
            "y_shift": shift,
            "u_scale": (us.std(0) + 1e-6).astype(np.float32),
            "e_mean": es.mean(0).astype(np.float32),
            "e_std": (es.std(0) + 1e-6).astype(np.float32),
            "profile": population_profile(ds, fallback=ys.mean(0))}


def population_profile(ds, fallback):
    """Mean P, Q, V of all meters of the dataset per time slot of the week
    [SLOTS, C], physical units, from real values in the dataset's time steps only.
    Slots without any data get the overall mean (fallback)."""
    C = len(fallback)
    total = np.zeros((SLOTS, C))
    count = np.zeros(SLOTS)
    for g, ok in zip(ds.grids, ds.step_ok):
        m = g["observed"] & ok[:, None]                            # [T, L] real values
        y = np.where(m[..., None], g["y"], 0.0)                    # [T, L, C]
        np.add.at(total, g["slot"], y.sum(1))
        np.add.at(count, g["slot"], m.sum(1))
    prof = total / np.maximum(count, 1)[:, None]
    prof[count == 0] = fallback
    return prof.astype(np.float32)


def to_physical(values, stats):
    """Scaled P, Q , V -> kW, kvar , p.u."""
    return values * stats["y_scale"] + stats.get("y_shift", 0)


# ----------------------------------------------------------------------- helpers
def year(y):
    """Step filter: only time steps in the given year, e.g. steps=year(2023)."""
    return lambda ts: np.array([str(s).startswith(str(y)) for s in ts])


def shared_meters(train_grids, test_grids, data_dir=PRO_DIR):
    """Meters that appear in both grid sets (= information leak in a by-grid split)."""
    def meters(gs):
        out = set()
        for g in gs:
            with np.load(data_dir / f"{g}.npz", allow_pickle=True) as d:
                out |= set(d["meter_ids"])
        return out
    return meters(train_grids) & meters(test_grids)


if __name__ == "__main__":
    grids = sorted(p.stem for p in PRO_DIR.glob("*.npz"))

    # Split by time: train on 2023 with new random gaps every epoch,
    # test on 2024 with fixed gaps so that scores are comparable between runs.
    train = ImputationDataset(grids, steps=year(2023))
    stats = fit_stats(train)
    train.stats = stats
    test = ImputationDataset(grids, steps=year(2024), stats=stats, fixed_gaps=True)
    print(f"{len(train)} training windows, {len(test)} test windows")

    s = train.sample(0)
    for k in ["x", "x_static", "edge_index", "edge_attr", "y", "target_mask"]:
        print(f"  {k:12s} {s[k].shape}")
    print(f"  hidden values in sample 0: {s['target_mask'].sum()}")

    if torch is not None:
        from torch_geometric.loader import DataLoader
        batch = next(iter(DataLoader(train, batch_size=8, shuffle=True)))
        print(batch)