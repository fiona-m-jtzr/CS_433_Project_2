# src/training.py
"""One training epoch, the same for train.py and train_optuna.py."""
import torch

from src.loss.combined_loss import combined_loss
from src.loss.regularisation import l2_penalty


def train_epoch(model, loader, opt, device, consts, y_scale, y_shift, loss_fn, lam, lam_V,
                l2_reg=0.0, grad_clip=5.0, first_stage_weight=0.0):
    """Train one epoch. Loss = data loss (loss_fn on the hidden values) + lam * power balance
    + lam_V * voltage drop (combined_loss) + l2_reg * L2 penalty, and for models with a first
    stage (first_stage_weight > 0, GRIN-lite) + first_stage_weight * data loss of the first stage.

    Returns the means over the batches:
        total                the whole loss that was minimised
        data, phys, volt     data loss, power-balance and voltage-drop residuals (unweighted)
        first                data loss of the first stage (unweighted)
        reg                  L2 penalty (weighted)
        mae_p_kw, mae_q_kvar, mae_v_pct   training MAE on the hidden values, physical units
                             (V in % of nominal), comparable with evaluate()"""
    model.train()
    sums = dict(total=0.0, data=0.0, phys=0.0, volt=0.0, first=0.0, reg=0.0)
    err = torch.zeros(3, device=device)
    n = torch.zeros(3, device=device)
    batches = 0
    for d in loader:
        d = d.to(device)
        if first_stage_weight > 0:
            pred, first = model(d, return_all=True)
        else:
            pred = model(d)
        loss, data, phys, volt = combined_loss(pred, d, consts, y_scale, y_shift, lam, lam_V,
                                               data_loss=loss_fn)
        if first_stage_weight > 0:
            first_loss = loss_fn(first, d.y, d.target_mask)
            loss = loss + first_stage_weight * first_loss
            sums["first"] += first_loss.item()
        if l2_reg > 0:
            reg = l2_reg * l2_penalty(model)
            loss = loss + reg
            sums["reg"] += reg.item()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        with torch.no_grad():                            # same errors as evaluate(), training batch
            m = d.target_mask.unsqueeze(-1).expand_as(d.y)
            err += ((pred - d.y).abs() * y_scale * m).sum((0, 1))
            n += m.sum((0, 1))
        sums["total"] += loss.item()
        sums["data"] += data.item()
        sums["phys"] += phys.item() if torch.is_tensor(phys) else float(phys)
        sums["volt"] += volt.item() if torch.is_tensor(volt) else float(volt)
        batches += 1

    out = {k: v / max(batches, 1) for k, v in sums.items()}
    mae = (err / n).tolist()
    out.update(mae_p_kw=mae[0], mae_q_kvar=mae[1], mae_v_pct=100 * mae[2])
    return out