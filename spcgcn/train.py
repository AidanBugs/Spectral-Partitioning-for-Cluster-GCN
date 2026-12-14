"""Cluster-GCN training loop over an arbitrary node partition."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import GCN, normalized_adj
from .partition import to_csr


class ClusterLoader:
    """Each batch is the induced subgraph on `clusters_per_batch` randomly
    chosen clusters, including the edges between them (Cluster-GCN's
    "stochastic multiple partitions")."""

    def __init__(self, A, parts, clusters_per_batch=1, seed=0):
        self.A = A
        self.clusters = [np.nonzero(parts == c)[0] for c in range(int(parts.max()) + 1)]
        self.clusters = [c for c in self.clusters if len(c)]
        self.q = clusters_per_batch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return -(-len(self.clusters) // self.q)

    def __iter__(self):
        if len(self.clusters) == 1:
            # Full-batch: the one batch never changes, so build it once.
            if not hasattr(self, "_full"):
                nodes = self.clusters[0]
                self._full = (torch.from_numpy(nodes), normalized_adj(self.A[nodes][:, nodes]))
            yield self._full
            return
        perm = self.rng.permutation(len(self.clusters))
        for i in range(0, len(perm), self.q):
            nodes = np.concatenate([self.clusters[j] for j in perm[i:i + self.q]])
            yield torch.from_numpy(nodes), normalized_adj(self.A[nodes][:, nodes])


@torch.no_grad()
def evaluate(model, x, adj_full, y, masks, device):
    """Full-graph inference. The graph is moved to `device` only for the call,
    so it does not count toward the training memory peak."""
    model.eval()
    pred = model(x.to(device), adj_full.to(device)).argmax(dim=-1).cpu()
    return {k: (pred[m] == y[m]).float().mean().item() for k, m in masks.items()}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_cluster_gcn(data, parts, num_layers=2, hidden=128, dropout=0.5, lr=0.01,
                      weight_decay=0.0, epochs=200, clusters_per_batch=1,
                      eval_every=5, seed=0, device="cpu", skip=True, log=False):
    """Train a GCN with Cluster-GCN minibatches over `parts`.

    `data` is a dict with CPU torch tensors x, y, edge_index, train_mask,
    val_mask, test_mask. Like Cluster-GCN, the full graph stays on the CPU and
    only each batch's subgraph is moved to `device`. Returns test accuracy at
    the best validation epoch, mean epoch time, and peak training GPU memory.
    """
    torch.manual_seed(seed)
    device = torch.device(device)
    x, y = data["x"], data["y"]
    n = x.size(0)
    A = to_csr(data["edge_index"].numpy(), n)
    adj_full = normalized_adj(A)
    masks = {k: data[f"{k}_mask"] for k in ("train", "val", "test")}

    model = GCN(x.size(1), hidden, int(y.max()) + 1, num_layers, dropout, skip).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = ClusterLoader(A, parts, clusters_per_batch, seed=seed)

    best = {"val": -1.0}
    epoch_times = []
    peak_mem = 0
    for epoch in range(1, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _sync(device)
        t0 = time.perf_counter()
        for nodes, adj in loader:
            m = masks["train"][nodes]
            if not m.any():
                continue
            opt.zero_grad()
            out = model(x[nodes].to(device), adj.to(device))
            loss = F.cross_entropy(out[m.to(device)], y[nodes][m].to(device))
            loss.backward()
            opt.step()
        _sync(device)
        epoch_times.append(time.perf_counter() - t0)
        if device.type == "cuda":
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated(device))

        if epoch % eval_every == 0 or epoch == epochs:
            acc = evaluate(model, x, adj_full, y, masks, device)
            if acc["val"] > best["val"]:
                best = {**acc, "epoch": epoch}
            if log:
                print(f"epoch {epoch:4d} loss {loss.item():.4f} "
                      f"train {acc['train']:.4f} val {acc['val']:.4f} test {acc['test']:.4f}")

    return {
        "best_epoch": best["epoch"],
        "train_acc": best["train"],
        "val_acc": best["val"],
        "test_acc": best["test"],
        # The first epoch pays one-time costs (CUDA context, kernel autotuning).
        "epoch_time": float(np.mean(epoch_times[1:] or epoch_times)),
        "peak_mem_mb": peak_mem / 2**20 if device.type == "cuda" else None,
    }
