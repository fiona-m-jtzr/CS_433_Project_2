# src/loss/regularisation.py
"""Weight regularisation."""


def l2_penalty(model):
    """Sum of squared weights of all weight matrices (not biases, not norm parameters)."""
    return sum(p.pow(2).sum() for p in model.parameters() if p.requires_grad and p.dim() > 1)