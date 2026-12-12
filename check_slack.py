"""
Why is the slack baseline worse than the profile for P?  Three checks:

1. Data: does the substation P match the sum of the meters (+ a few % losses)?
2. Sums: is the slack baseline right about the SUM of the hidden meters per time step?
   (It should be, up to the losses: that is all the substation tells us.)
3. Error measure: MAE vs RMSE per meter. An equal split predicts the MEAN of the hidden
   meters; the MAE rewards the MEDIAN, which is much lower for skewed household loads.

    python check_slack.py <grid_name> [--graph kron]
"""
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from config import PRO_DIR
from src.command_interface import between
from src.data.dataset import ImputationDataset, GapConfig, fit_stats
from src.baselines import profile_baseline, slack_baseline, window_baseline

grid = sys.argv[1]
gaps = GapConfig(point_rate=0.0, block_prob=0.0, block_min=0, block_max=0, whole_prob=0.5)

# ---- 1. data: substation vs sum of meters, where all meters are measured
g = np.load(PRO_DIR / f"{grid}.npz", allow_pickle=True)
u, y, obs = g["u"], g["y"], g["observed"]
full = obs.all(1)
s_m, s_u = y[full, :, 0].sum(1), u[full, 0]
print(f"1. DATA ({grid}: {y.shape[1]} meters, {full.sum()} time steps with all meters measured,"
      f" {100 * (1 - obs.mean()):.1f} % real gaps)")
if full.any():
    print(f"   mean P: substation {s_u.mean():.2f} kW, sum of meters {s_m.mean():.2f} kW,"
          f" ratio {s_u.mean() / s_m.mean():.3f}")
    print(f"   |substation - sum of meters|: mean {np.abs(s_u - s_m).mean():.2f} kW,"
          f" max {np.abs(s_u - s_m).max():.2f} kW")
    print(f"   correlation {np.corrcoef(s_u, s_m)[0, 1]:.4f}  (should be ~1)")
else:
    print("   no time step with all meters measured: compare with the observed ones only")
    s_m = np.where(obs, y[..., 0], 0).sum(1)
    print(f"   mean P: substation {u[:, 0].mean():.2f} kW, sum of measured meters {s_m.mean():.2f} kW")

# ---- 2. and 3. on the validation period of this grid
train = ImputationDataset([grid], steps=between("2023-01-01", "2024-01-01"), window=96, stride=96, gaps=gaps)
stats = fit_stats(train)
val = ImputationDataset([grid], steps=between("2024-01-01", "2024-07-01"), window=288, stride=288,
                        gaps=gaps, stats=stats, fixed_gaps=True)
ys, yh = torch.tensor(stats["y_scale"]), torch.tensor(stats["y_shift"])
prof_s = (torch.tensor(stats["profile"]) - yh) / ys

res = {k: dict(abs=0.0, sq=0.0, n=0, sum_err=0.0, steps=0) for k in ("window", "profile", "slack")}
with torch.no_grad():
    for d in DataLoader(val, batch_size=4):
        prof = profile_baseline(d, prof_s)
        preds = {"window": window_baseline(d), "profile": prof,
                 "slack": slack_baseline(d, ys, yh, prof)}
        hid = d.target_mask                                           # [N, W]
        true_p = d.y[..., 0] * ys[0]                                  # kW (P is not shifted)
        for k, p in preds.items():
            e = (p[..., 0] * ys[0] - true_p)[hid]
            r = res[k]
            r["abs"] += e.abs().sum().item(); r["sq"] += (e ** 2).sum().item(); r["n"] += e.numel()
            # error of the SUM over hidden meters, per graph and time step
            B, W = d.num_graphs, d.x.shape[1]
            err_sum = torch.zeros(B, W).index_add_(0, d.batch, (p[..., 0] * ys[0] - true_p) * hid)
            has = torch.zeros(B, W).index_add_(0, d.batch, hid.float()) > 0
            r["sum_err"] += err_sum[has].abs().sum().item(); r["steps"] += has.sum().item()

print("\n2./3. VALIDATION, hidden P values (kW)")
print(f"   {'baseline':10s} {'MAE':>8s} {'RMSE':>8s} {'|error of the sum| per step':>30s}")
for k, r in res.items():
    print(f"   {k:10s} {r['abs'] / r['n']:8.3f} {np.sqrt(r['sq'] / r['n']):8.3f} "
          f"{r['sum_err'] / r['steps']:30.2f}")
print("\nExpected if the data are consistent: slack has by far the smallest error of the SUM\n"
      "(only the losses) and the smallest RMSE; its MAE may still be worse (mean vs median).")