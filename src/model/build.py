# src/model/build.py
"""Turn model names into models for both train.py and train_optuna.py."""
from src.model.GNN import GNN
from src.model.GRU import GRU
from src.model.STGNN import STGNN
from src.model.GRIN_lite import GRINLite

MODELS = ("gnn", "gru", "stgnn", "grin_lite")

def build_model(cfg, hidden, layers, sizes):
    """cfg: model, gnn_slack, aggr, kernel_size, graph_conv;
    hidden, layers: given separately, because train_optuna.py tunes them;
    sizes: in_dim, static_dim, edge_dim, out_dim from a sample."""
    name = cfg["model"]
    if name == "gnn":                    # message passing only (purely spatial)
        return GNN(hidden=hidden, layers=layers, slack=cfg["gnn_slack"], aggr=cfg["aggr"], **sizes)
    if name == "gru":                    # GRU only (purely temporal)
        return GRU(hidden=hidden, layers=layers, **sizes)
    if name == "stgnn":                  # STGNN-DAE: causal temporal conv -> graph conv -> temporal conv
        return STGNN(hidden=hidden, layers=layers, kernel_size=cfg["kernel_size"],
                     graph_conv=cfg["graph_conv"], **sizes)
    if name == "grin_lite":              # GRIN with a standard GRU cell
        return GRINLite(hidden=hidden, layers=layers, slack=cfg["gnn_slack"], aggr=cfg["aggr"], **sizes)
    raise ValueError(f"unknown model {name!r}: use one of {MODELS}")