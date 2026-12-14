# src/evaluation.py
"""Evaluation of a model on the hidden values used by train.py and train_optuna.py.
Baselines: src/baselines.py."""

import torch

@torch.no_grad()
def evaluate(model, loader, y_scale, device):
    """Mean absolute error of the model on hidden values: P in kW, Q in kvar, V in % of
    nominal voltage. Plus val_MAE and val_MSE: the errors in scaled units, all channels
    together, i.e. the same quantities as the training data loss (--data_loss mae / mse)."""
    model.eval()
    err_m = torch.zeros(3, device=device)
    err_s = torch.zeros((), device=device)               # absolute errors, scaled
    sq_s = torch.zeros((), device=device)                # squared errors, scaled
    n = torch.zeros(3, device=device)
    for d in loader:
        d = d.to(device)
        pred = model(d)
        m = d.target_mask.unsqueeze(-1).expand_as(d.y)
        err_m += ((pred - d.y).abs() * y_scale * m).sum((0, 1))
        err_s += ((pred - d.y).abs() * m).sum()
        sq_s += (((pred - d.y) ** 2) * m).sum()
        n += m.sum((0, 1))
    val_MAE = (err_s / n.sum()).item()
    val_MSE = (sq_s / n.sum()).item()
    err_m = (err_m / n).tolist()
    return {"mae_p_kw": err_m[0], "mae_q_kvar": err_m[1], "mae_v_pct": 100 * err_m[2],
            "val_MAE": val_MAE, "val_MSE": val_MSE}