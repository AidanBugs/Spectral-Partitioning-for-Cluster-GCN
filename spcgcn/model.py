"""Plain-PyTorch GCN so training does not depend on torch_geometric internals."""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalized_adj(A):
    """D^-1/2 (A + I) D^-1/2 as a torch sparse tensor, from a scipy matrix."""
    A = A + sp.eye(A.shape[0], format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
    A = (d_inv_sqrt @ A @ d_inv_sqrt).tocoo()
    idx = torch.from_numpy(np.vstack([A.row, A.col]).astype(np.int64))
    val = torch.from_numpy(A.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, A.shape, check_invariants=False).coalesce()


class GCN(nn.Module):
    """GCN where, with `skip`, each layer computes A_hat H W + H W_self: the
    node's own features get a separate path instead of being averaged in with
    its neighbors. This matters on heterophilous graphs and for deeper models."""

    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5, skip=True):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.self_lins = (nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
                          if skip else None)
        self.dropout = dropout

    def forward(self, x, adj):
        for i, lin in enumerate(self.lins):
            x = F.dropout(x, self.dropout, self.training)
            h = torch.sparse.mm(adj, lin(x))
            if self.self_lins is not None:
                h = h + self.self_lins[i](x)
            x = F.relu(h) if i < len(self.lins) - 1 else h
        return x
