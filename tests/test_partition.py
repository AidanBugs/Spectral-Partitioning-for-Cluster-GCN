"""Sanity checks on a synthetic stochastic block model. Run with pytest or
`python -m tests.test_partition`."""

import numpy as np
import torch

from spcgcn.partition import (_entropy, partition_stats, spectral_partition,
                              sweep_scores, to_csr)
from spcgcn.train import train_cluster_gcn


def sbm(sizes, p_in, p_out, seed=0):
    rng = np.random.default_rng(seed)
    block = np.repeat(np.arange(len(sizes)), sizes)
    n = len(block)
    prob = np.where(block[:, None] == block[None, :], p_in, p_out)
    upper = np.triu(rng.random((n, n)) < prob, k=1)
    row, col = np.nonzero(upper)
    return np.vstack([row, col]), n, block


def test_sweep_matches_brute_force():
    ei, n, y = sbm([15, 15], 0.4, 0.05)
    A = to_csr(ei, n)
    mask = np.random.default_rng(1).random(n) < 0.6
    order = np.random.default_rng(2).permutation(n)
    phi, ig = sweep_scores(A, order, y, mask, 2)
    D = A.toarray()
    deg = D.sum(1)
    counts_all = np.bincount(y[mask], minlength=2)[None].astype(float)
    for k in range(1, n):
        S = np.zeros(n, bool)
        S[order[:k]] = True
        cut = D[S][:, ~S].sum()
        denom = min(deg[S].sum(), deg[~S].sum())
        assert np.isclose(phi[k], cut / denom if denom else 0.0)
        cl = np.bincount(y[S & mask], minlength=2)[None].astype(float)
        cr = np.bincount(y[~S & mask], minlength=2)[None].astype(float)
        wl = cl.sum() / counts_all.sum()
        expect = _entropy(counts_all)[0] - wl * _entropy(cl)[0] - (1 - wl) * _entropy(cr)[0]
        assert np.isclose(ig[k], expect)


def test_conductance_recovers_blocks():
    ei, n, y = sbm([50] * 4, 0.3, 0.01)
    parts = spectral_partition(ei, n, y, np.ones(n, bool), 4, gamma=1.0, lam=0.0)
    stats = partition_stats(ei, n, parts, y, np.ones(n, bool))
    assert stats["num_parts"] == 4
    assert stats["edge_within_frac"] > 0.9
    assert stats["label_entropy"] < 0.2


def test_negative_lambda_mixes_labels():
    ei, n, y = sbm([50] * 4, 0.3, 0.01)
    mask = np.ones(n, bool)
    pure = partition_stats(ei, n, spectral_partition(ei, n, y, mask, 4, 0.0, 1.0), y, mask)
    mixed = partition_stats(ei, n, spectral_partition(ei, n, y, mask, 4, 0.0, -1.0), y, mask)
    assert mixed["label_entropy"] > pure["label_entropy"] + 0.5


def test_training_runs():
    ei, n, y = sbm([60] * 3, 0.2, 0.01)
    rng = np.random.default_rng(0)
    x = torch.from_numpy(np.eye(3)[y] + rng.normal(0, 1.0, (n, 3))).float()
    split = rng.random(n)
    data = {"x": x, "y": torch.from_numpy(y), "edge_index": torch.from_numpy(ei),
            "train_mask": torch.from_numpy(split < 0.5),
            "val_mask": torch.from_numpy((split >= 0.5) & (split < 0.75)),
            "test_mask": torch.from_numpy(split >= 0.75)}
    parts = spectral_partition(ei, n, y, split < 0.5, 6, gamma=1.0, lam=0.5)
    res = train_cluster_gcn(data, parts, hidden=16, epochs=50, clusters_per_batch=2)
    assert res["test_acc"] > 0.8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
