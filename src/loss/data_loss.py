# src/loss/data_loss.py
"""Data loss on the hidden values (the artificial gaps of src/data/dataset.py)."""


def masked_mae(pred, target, mask):
    """Mean absolute error over the hidden values only (torch tensors).
    pred, target: [N, W, C]; mask: [N, W] (True = hidden, P, Q and V hidden together).
    Minimised by the MEDIAN."""
    m = mask.unsqueeze(-1).expand_as(target)
    return (pred - target).abs()[m].mean()


def masked_mse(pred, target, mask):
    """Mean squared error over the hidden values only (torch tensors).
    Minimised by the MEAN, which agrees with the power balance."""
    m = mask.unsqueeze(-1).expand_as(target)
    return ((pred - target) ** 2)[m].mean()


DATA_LOSSES = {"mae": masked_mae, "mse": masked_mse}    # --data_loss