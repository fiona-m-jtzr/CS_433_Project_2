# src/reporting.py
"""Showing results: training curves (PNG), printed baseline tables, values for W&B."""
import numpy as np
import pandas as pd

from src.baselines import BASELINES


def plot_curves(history, path, title, baselines=None):
    """Training curves as one PNG: loss, loss parts, learning rate, and the training and
    validation MAE of P, Q, V against the baselines of src/baselines.py (if given). Returns the path, or None without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")                    # no screen on the cluster
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    h = pd.DataFrame(history)
    ep = h["epoch"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))

    a = ax[0, 0]
    a.plot(ep, h["train_loss"], "o-", label="training")
    a.plot(ep, h["val_score"], "o-", label="validation")
    a.set(title="Data loss on hidden values (scaled)", xlabel="epoch", ylabel="loss")
    a.legend(fontsize=7)

    a = ax[0, 1]
    a.plot(ep, h["part_total"], "ko-", lw=2, label="total")
    for key, label in (("part_data", "data"), ("part_phys", "physics (λ · residual)"),
                       ("part_volt", "voltage (λ_V · residual)"),
                       ("part_first", "first stage (GRIN_lite)"), ("part_reg", "L2 regularisation")):
        if h[key].abs().sum() > 0:               # leave out parts that are switched off
            a.plot(ep, h[key], "o-", label=label)
    a.set(title="Training loss and its parts", xlabel="epoch", ylabel="loss")
    a.legend(fontsize=7)

    a = ax[0, 2]
    a.plot(ep, h["lr"], "o-")
    a.set(title="Learning rate", xlabel="epoch", ylabel="lr", yscale="log")

    # baselines per quantity: substation split and the meter's own window for P and Q,
    # the neighbours for V
    styles = {"slack": "--", "window": ":", "neighbour": "--"}
    for a, key, unit, bases in ((ax[1, 0], "p_kw", "kW", ("slack", "window")),
                                (ax[1, 1], "q_kvar", "kvar", ("slack", "window")),
                                (ax[1, 2], "v_pct", "% of nominal", ("neighbour",))):
        a.plot(ep, h[f"train_mae_{key}"], "o-", label="training")
        a.plot(ep, h[f"val_mae_{key}"], "o-", label="validation")
        for base in bases:
            if baselines and f"{base}_mae_{key}" in baselines:
                a.axhline(baselines[f"{base}_mae_{key}"], color="grey", ls=styles[base],
                          label=f"{base} baseline (validation)")
        a.set(title=f"MAE {key.split('_')[0].upper()}", xlabel="epoch", ylabel=unit)
        a.legend(fontsize=7)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def baseline_table(b):
    """Baseline errors as printable lines."""
    return "\n".join(f"  {name:10s} P {b[f'{name}_mae_p_kw']:.3f} kW  Q {b[f'{name}_mae_q_kvar']:.3f} kvar  "
                     f"V {b[f'{name}_mae_v_pct']:.3f} %" for name in BASELINES)


def finite(d):
    """Replace inf / nan by None (W&B summaries and metadata are JSON)."""
    return {k: (v if not isinstance(v, float) or np.isfinite(v) else None) for k, v in d.items()}

