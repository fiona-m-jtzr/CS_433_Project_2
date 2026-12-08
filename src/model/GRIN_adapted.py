"""
Unidirectional GRIN for imputing smart-meter values in LV grids.

Derived from the official GRIN implementation
    Cini, Marisca, Alippi, "Filling the G_ap_s: Multivariate Time Series Imputation
    by Graph Neural Networks", ICLR 2022
    https://github.com/Graph-Machine-Learning-Group/grin
The structure, order of operations and names follow these files of that repository:
    lib/nn/layers/spatial_conv.py   SpatialConvOrderK  -> EdgeConvOrderK  (here)
    lib/nn/layers/gcrnn.py          GCGRUCell          -> EdgeGRUCell     (here)
    lib/nn/layers/gril.py           SpatialDecoder     -> SpatialDecoder  (here)
    lib/nn/layers/gril.py           GRIL               -> GRIL            (here)

Changes with respect to the original:
 1. Graph convolution with EDGE FEATURES. SpatialConvOrderK propagates over fixed
    adjacency matrices (diffusion convolution). EdgeConvOrderK propagates with a
    weight per edge and channel learned from the edge features (R, X, B, I_max,
    edge type): w_ij = sigmoid(Linear(edge_attr_ij)). As in the original, the hops
    1..K are concatenated (plus the node itself if include_self) and mixed by one
    linear layer. Mean aggregation corresponds to the random-walk normalisation
    of the adjacency matrix used in the original.
 2. Unidirectional only (no BiGRIL): only past and present values are used.
 3. Graphs of different size in one batch (PyG layout, nodes of all grids stacked),
    so: tensors are [nodes, features] per step instead of [batch, features, nodes];
    nn.Linear instead of Conv1d with kernel 1 (the same operation); zero initial
    state instead of a learned h0 per node (needs a fixed node set);
    LayerNorm per node instead of GroupNorm(1) over all nodes of a sample.
 4. One visibility flag per node and step, shared by P, Q and V. At the slack node
    only P and Q (substation measurement) count as observed.
 5. Calendar and static node features are passed as exogenous input u.
 No spatial attention block (global_att in the original).
"""
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


class EdgeConvOrderK(MessagePassing):
    """Counterpart of SpatialConvOrderK: K hops of propagation, concatenated, then one
    linear layer. Each edge scales the message per channel by a gate computed from its
    features, instead of a fixed adjacency weight.
        x: [N, c_in] -> [N, c_out]"""

    def __init__(self, c_in, c_out, edge_dim, order=2, include_self=True):
        super().__init__(aggr="mean", node_dim=0)
        self.order, self.include_self = order, include_self
        self.edge_gate = nn.Linear(edge_dim, c_in)        # plays the role of the adjacency weights
        self.mlp = nn.Linear((order + int(include_self)) * c_in, c_out)

    def forward(self, x, edge_index, edge_attr):
        w = torch.sigmoid(self.edge_gate(edge_attr))     # [E, c_in], the same for every hop
        out = [x] if self.include_self else []
        x1 = x
        for _ in range(self.order):                       # hop 1, 2, ..., K
            x1 = self.propagate(edge_index, x=x1, w=w)
            out.append(x1)
        return self.mlp(torch.cat(out, dim=-1))

    def message(self, x_j, w):
        return w * x_j                                    # [E, c_in]

class EdgeMessageLayer(MessagePassing):
    """Message passing applied independtly at each time step.
    x : [N, W, H]  (node_dim=0 -> node dimension is the 1st one)
    Message from neighbor j is modulated by an operation computed from edge_attr."""

    def __init__(self, hidden, edge_dim, dropout):
        super().__init__(aggr="mean", node_dim=0)
        self.msg = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(edge_dim, hidden)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, edge_index, edge_attr):
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr)   # [N, W, H]
        out = self.update_mlp(torch.cat([x, agg], dim=-1))
        return self.norm(x + out)                                    # residual

    def message(self, x_j, edge_attr):
        # x_j : [E, W, H] ; edge_attr : [E, edge_dim]
        gate = torch.sigmoid(self.gate(edge_attr)).unsqueeze(1)      # [E, 1, H]
        return self.msg(x_j) * gate


class EdgeGRUCell(nn.Module):
    """Counterpart of GCGRUCell: a GRU cell whose gates and candidate are computed by
    graph convolutions. Same names as the original (forget_gate is the reset gate r)
    and same update rule: h = u * h + (1 - u) * c."""

    def __init__(self, d_in, num_units, edge_dim, order=2):
        super().__init__()
        c_in = d_in + num_units
        self.forget_gate = EdgeConvOrderK(c_in, num_units, edge_dim, order)
        self.update_gate = EdgeConvOrderK(c_in, num_units, edge_dim, order)
        self.c_gate = EdgeConvOrderK(c_in, num_units, edge_dim, order)

    def forward(self, x, h, edge_index, edge_attr):
        x_gates = torch.cat([x, h], dim=-1)
        r = torch.sigmoid(self.forget_gate(x_gates, edge_index, edge_attr))
        u = torch.sigmoid(self.update_gate(x_gates, edge_index, edge_attr))
        c = torch.tanh(self.c_gate(torch.cat([x, r * h], dim=-1), edge_index, edge_attr))
        return u * h + (1 - u) * c


class SpatialDecoder(nn.Module):
    """Counterpart of SpatialDecoder: second-stage imputation from the NEIGHBOURS
    (include_self=False), combined with the node's own state h.
    Note: with order > 1, a node's own input can come back over two hops
    (i -> j -> i); the original avoids this with self-loop-free k-order supports.
    order=1 (default) has no such path."""

    def __init__(self, d_in, d_model, d_out, edge_dim, order=1):
        super().__init__()
        self.lin_in = nn.Linear(d_in, d_model)
        self.graph_conv = EdgeConvOrderK(d_model, d_model, edge_dim, order=order, include_self=False)
        self.lin_out = nn.Linear(2 * d_model, d_model)
        self.read_out = nn.Linear(2 * d_model, d_out)
        self.activation = nn.PReLU()

    def forward(self, x, m, h, u, edge_index, edge_attr):
        x_in = self.lin_in(torch.cat([x, m, u, h], dim=-1))          # same order as original
        out = self.graph_conv(x_in, edge_index, edge_attr)           # neighbours only
        out = self.activation(self.lin_out(torch.cat([out, h], dim=-1)))
        out = torch.cat([out, h], dim=-1)
        return self.read_out(out), out


class GRIL(nn.Module):
    """Counterpart of GRIL (one direction). Per time step:
        1. first stage    xs_hat_1 = first_stage(h)             (from the past only)
        2. fill           x = where(m, x, xs_hat_1)
        3. spatial dec.   xs_hat_2 = spatial_decoder(x, m, h, u) (from the neighbours)
        4. fill           x = where(m, x, xs_hat_2)
        5. state update   h = update_state([x, m, u], h)         (stacked EdgeGRUCells)
    Returns imputations (xs_hat_2) and first-stage predictions (xs_hat_1), [N, W, C]."""

    def __init__(self, input_size, hidden_size, u_size, edge_dim, n_layers=1,
                 kernel_size=2, decoder_order=1, dropout=0.0, layer_norm=False):
        super().__init__()
        self.hidden_size, self.n_layers = hidden_size, n_layers
        rnn_input_size = 2 * input_size + u_size                    # values, mask, exogenous
        self.cells = nn.ModuleList([
            EdgeGRUCell(rnn_input_size if i == 0 else hidden_size, hidden_size, edge_dim, kernel_size)
            for i in range(n_layers)])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) if layer_norm else nn.Identity() for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.first_stage = nn.Linear(hidden_size, input_size)
        self.spatial_decoder = SpatialDecoder(d_in=rnn_input_size + hidden_size, d_model=hidden_size,
                                              d_out=input_size, edge_dim=edge_dim, order=decoder_order)

    def update_state(self, x, h, edge_index, edge_attr):
        rnn_in, h = x, list(h)
        for layer in range(self.n_layers):
            rnn_in = h[layer] = self.norms[layer](self.cells[layer](rnn_in, h[layer], edge_index, edge_attr))
            if self.dropout is not None and layer < self.n_layers - 1:
                rnn_in = self.dropout(rnn_in)
        return h

    def forward(self, x, mask, u, edge_index, edge_attr):
        """x: [N, W, C] values (anything where mask is False), mask: [N, W, C] bool,
        u: [N, W, U] exogenous inputs."""
        N, W, _ = x.shape
        h = [x.new_zeros(N, self.hidden_size) for _ in range(self.n_layers)]
        imputations, predictions = [], []
        for step in range(W):
            x_s, m_s, u_s = x[:, step], mask[:, step], u[:, step]
            m_f = m_s.float()
            h_s = h[-1]
            xs_hat_1 = self.first_stage(h_s)                         # 1. from the past
            x_s = torch.where(m_s, x_s, xs_hat_1)                    # 2.
            xs_hat_2, _ = self.spatial_decoder(x_s, m_f, h_s, u_s, edge_index, edge_attr)   # 3.
            x_s = torch.where(m_s, x_s, xs_hat_2)                    # 4.
            h = self.update_state(torch.cat([x_s, m_f, u_s], dim=-1), h, edge_index, edge_attr)  # 5.
            imputations.append(xs_hat_2)
            predictions.append(xs_hat_1)
        return torch.stack(imputations, dim=1), torch.stack(predictions, dim=1)


class ImputationGRIN(nn.Module):
    """Wrapper for our data: same constructor arguments and output as ImputationGNN,
    so train.py can use either model.
        d.x = [P, Q, V, visible, calendar...]  (scaled; hidden values are 0)
        output: [N, W, out_dim] imputation (second stage)
        forward(d, return_all=True) also returns the first-stage predictions."""

    def __init__(self, hidden=64, layers=1, dropout=0.0, in_dim=10, static_dim=4, edge_dim=7,
                 out_dim=3, kernel_size=2, decoder_order=1, layer_norm=True):
        super().__init__()
        self.out_dim = out_dim
        u_size = (in_dim - out_dim - 1) + static_dim                # calendar + static features
        self.gril = GRIL(input_size=out_dim, hidden_size=hidden, u_size=u_size, edge_dim=edge_dim,
                         n_layers=layers, kernel_size=kernel_size, decoder_order=decoder_order,
                         dropout=dropout, layer_norm=layer_norm)

    def forward(self, d, return_all=False):
        C, W = self.out_dim, d.x.shape[1]
        x = d.x[..., :C]
        mask = (d.x[..., C:C + 1] > 0.5).expand(-1, -1, C).clone()  # one flag for P, Q, V
        slack = d.x_static[:, 2] > 0
        mask[slack, :, 2:] = False                                   # slack: only P, Q measured
        u = torch.cat([d.x[..., C + 1:], d.x_static.unsqueeze(1).expand(-1, W, -1)], dim=-1)
        imputation, prediction = self.gril(x, mask, u, d.edge_index, d.edge_attr)
        return (imputation, prediction) if return_all else imputation