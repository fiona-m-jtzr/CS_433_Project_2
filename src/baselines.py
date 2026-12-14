# src/baselines.py
"""
Baselines for the imputation of hidden meter values, without any learning.

    window     calculates the mean value over visible values in the timeseries for P, Q and V

    profile    typical behaviour: the mean P, Q, V of all TRAINING meters at the same
               time slot of the week (stats["profile"] from fit_stats)
    slack      the substation measurement: at every time step,
                   P_slack - sum of the visible meters
               is split equally among the meters that are not visible (P and Q);
               line losses are neglected (a few %). V: profile.
    neighbour  the grid: V of the visible meters, spread over the graph to the hidden
               ones (feature propagation: repeated mean over neighbours). P, Q: profile.
               Algorithm from (Rossi et al., 2022)

Taking P, Q from "slack" and V from "neighbour" gives the best of the three per quantity.

The baselines only read the visible values (d.x) and the substation P, Q (d.slack_pq),
never the hidden true values. They do not change during training: compute them once,
for the validation and the test set:

    base = evaluate_baselines(loaders["val"], stats, device)
    # {"profile_mae_p_kw": ..., "slack_mae_p_kw": ..., "neighbour_mae_v_pct": ..., ...}
"""
import torch

BASELINES = ("window", "profile", "slack", "neighbour") 

P, Q, V, VIS = 0, 1, 2, 3            # columns of d.x: [P, Q, V, visible, calendar...]
IS_METER = 1                         # column of x_static: [is_bus, is_meter, is_slack, voltage_kV]


def _batch(d):
    """Graph of every node, and number of graphs (also for a single, unbatched graph)."""
    b = getattr(d, "batch", None)
    if b is None:
        b = torch.zeros(d.x.shape[0], dtype=torch.long, device=d.x.device)
    return b, int(b.max()) + 1


def _visible(d):
    """[N, W] bool: meter values the model sees (the slack's flag is not a meter value)."""
    meter = d.x_static[:, IS_METER] > 0.5
    return (d.x[..., VIS] > 0.5) & meter[:, None], meter

def window_baseline(d):
    """Simple reference: every hidden value = the meter's mean of its visible values
    in the same window (P, Q and V). The model has to beat this to be useful.
    x = [P, Q, V, visible, calendar...]"""
    vals, vis = d.x[..., :3], d.x[..., 3:4]
    mean = (vals * vis).sum(1, keepdim=True) / vis.sum(1, keepdim=True).clamp(min=1)
    return mean.expand_as(vals)


def profile_baseline(d, profile_s):
    """Population profile at each node's time slot. profile_s: [SLOTS, C], SCALED.
    Returns [N, W, C], scaled."""
    batch, B = _batch(d)
    W = d.x.shape[1]
    slot = d.slot.view(B, W)[batch]                                  # [N, W]
    return profile_s[slot]


def slack_baseline(d, y_scale, y_shift, fill):
    """P, Q of every meter that is not visible = equal share of what the substation
    measures and the visible meters do not explain. fill: [N, W, C] scaled (for V).
    Returns [N, W, C], scaled."""
    batch, B = _batch(d)
    W = d.x.shape[1]
    vis, meter = _visible(d)
    pq = d.x[..., :2] * y_scale[:2] + y_shift[:2]                    # visible values, kW / kvar
    seen = torch.zeros(B, W, 2, device=d.x.device).index_add_(
        0, batch, pq * vis.unsqueeze(-1))                            # [B, W, 2] sum of visible
    n_miss = torch.zeros(B, W, device=d.x.device).index_add_(
        0, batch, (meter[:, None] & ~vis).float())                   # [B, W] meters not visible
    share = (d.slack_pq.view(B, W, 2) - seen) / n_miss.clamp(min=1).unsqueeze(-1)
    out = fill.clone()
    out[..., :2] = (share[batch] - y_shift[:2]) / y_scale[:2]        # back to scaled units
    return out


def neighbour_baseline(d, fill, max_iter=200, extra_iter=20):
    """V of the visible meters spread over the graph: in every step, each node that is
    not a visible meter takes the mean V of its neighbours that already have a value.
    Runs until every reachable node has a value, then extra_iter more steps to smooth.
    Nodes that are never reached keep fill. Returns [N, W, C], scaled."""
    vis, _ = _visible(d)
    v0 = d.x[..., V]                                                  # scaled, 0 where hidden
    src, dst = d.edge_index
    val, have = torch.where(vis, v0, torch.zeros_like(v0)), vis.clone()
    left = extra_iter
    for _ in range(max_iter):
        h = have.float()
        s = torch.zeros_like(val).index_add_(0, dst, val[src] * h[src])
        c = torch.zeros_like(val).index_add_(0, dst, h[src])
        new_have = vis | (c > 0)
        val = torch.where(vis, v0, s / c.clamp(min=1))
        grown = bool((new_have != have).any())
        have = new_have
        if not grown:                                                 # all reachable nodes filled
            left -= 1
            if left <= 0:
                break
    out = fill.clone()
    out[..., V] = torch.where(have, val, fill[..., V])
    return out


@torch.no_grad()
def evaluate_baselines(loader, stats, device):
    """MAE of the three baselines on the hidden values of a loader, per quantity:
    P in kW, Q in kvar, V in % of nominal voltage (as evaluate() in train.py).
    Returns {"<name>_mae_p_kw": ..., "<name>_mae_q_kvar": ..., "<name>_mae_v_pct": ...}."""
    y_scale = torch.as_tensor(stats["y_scale"], device=device)
    y_shift = torch.as_tensor(stats["y_shift"], device=device)
    profile_s = (torch.as_tensor(stats["profile"], device=device) - y_shift) / y_scale

    names = BASELINES
    err = {k: torch.zeros(3, device=device) for k in names}
    n = torch.zeros(3, device=device)
    for d in loader:
        d = d.to(device)
        meter = d.x_static[:, IS_METER] > 0.5
        if (d.target_mask & ~meter[:, None]).any():
            raise ValueError("hidden values on nodes that are not marked as meters in x_static")
        m = d.target_mask.unsqueeze(-1).expand_as(d.y)
        prof = profile_baseline(d, profile_s)
        preds = {"window": window_baseline(d),
                 "profile": prof,
                 "slack": slack_baseline(d, y_scale, y_shift, prof),
                 "neighbour": neighbour_baseline(d, prof)}
        for k, p in preds.items():
            err[k] += ((p - d.y).abs() * y_scale * m).sum((0, 1))
        n += m.sum((0, 1))
    out = {}
    for k in names:
        e = (err[k] / n).tolist()
        out.update({f"{k}_mae_p_kw": e[0], f"{k}_mae_q_kvar": e[1], f"{k}_mae_v_pct": 100 * e[2]})
    return out