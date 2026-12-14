"""Graph partitioners for Cluster-GCN.

`spectral_partition` does recursive bisection. Each bisection sorts the nodes
of the current subgraph by its Fiedler vector and sweeps every prefix cut S,
picking the one minimizing

    gamma * phi(S) - lambda * IG(S)

where phi(S) = cut(S, S') / min(vol(S), vol(S')) is conductance and IG(S) is
the Shannon information gain of the split w.r.t. node labels. Only labels of
nodes in `label_mask` (normally the training set) are used, so val/test
labels never leak into the partition.

By default IG is divided by log2(C) for C classes. IG <= H(labels) <= log2(C),
so this puts IG in [0, 1] like phi and keeps lambda comparable across datasets.

`metis_partition` is the Cluster-GCN baseline.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, ArpackNoConvergence

DENSE_EIG_LIMIT = 1000


def to_csr(edge_index, num_nodes):
    """Symmetric, unweighted, loop-free CSR adjacency from a [2, E] edge array."""
    row, col = np.asarray(edge_index)
    keep = row != col
    row, col = row[keep], col[keep]
    A = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes)).tocsr()
    A = A + A.T
    A.data[:] = 1.0
    return A


def _two_smallest(L, seed):
    """Eigenvectors for the two smallest eigenvalues of the normalized Laplacian L.

    Uses shift-invert: eigsh on (L - sigma I)^-1 turns the smallest eigenvalues
    of L into the largest, well-separated ones, so ARPACK converges even when
    lambda_2 is ~1e-8 (chain-like graphs such as Roman-Empire). Iterating on the
    largest eigenvalues of D^-1/2 A D^-1/2 instead cannot resolve such gaps and
    returns a mix of low eigenvectors. sigma < 0 keeps L - sigma I nonsingular.
    """
    n = L.shape[0]
    v0 = np.random.default_rng(seed).standard_normal(n)
    try:
        _, vecs = eigsh(L.tocsc(), k=2, sigma=-1e-3, which="LM", v0=v0)
        return vecs
    except (RuntimeError, ArpackNoConvergence):
        pass
    # Fallback: plain Lanczos on the largest eigenvalues of I - L.
    try:
        _, vecs = eigsh(sp.eye(n) - L, k=2, which="LA", v0=v0, tol=1e-8, maxiter=n * 10)
    except ArpackNoConvergence as e:
        vecs = e.eigenvectors
        if vecs.shape[1] < 2:
            raise
    return vecs


def fiedler_vector(A, seed=0):
    """Random-walk Fiedler vector D^-1/2 v2, where v2 is the second eigenvector
    of the normalized Laplacian I - D^-1/2 A D^-1/2."""
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0))
    L = sp.eye(n) - sp.diags(d_inv_sqrt) @ A @ sp.diags(d_inv_sqrt)

    if n <= DENSE_EIG_LIMIT:
        _, vecs = np.linalg.eigh(L.toarray())
        vecs = vecs[:, :2]
    else:
        vecs = _two_smallest(L, seed)

    # The trivial eigenvector is sqrt(deg). Project it out of both candidates
    # and keep the one with the most left: that is v2 normally, and still a
    # nontrivial component-separating vector when lambda_2 = 0 is repeated
    # (a disconnected subgraph), where eigenvalue order alone is arbitrary.
    u = np.sqrt(deg)
    u = u / max(np.linalg.norm(u), 1e-300)
    resid = vecs - np.outer(u, u @ vecs)
    v = resid[:, np.argmax(np.linalg.norm(resid, axis=0))]
    return d_inv_sqrt * v


def spectral_order(A, seed=0):
    """Node order for the sweep cut: the Fiedler ordering, per connected component.

    After a few bisections pieces are often disconnected (on PubMed, 26 of 31
    bisections). There lambda_2 = 0 is repeated and the "Fiedler vector" is an
    arbitrary mix of component indicators, so instead each component is sorted
    by its own Fiedler vector and the components are laid out largest first.
    The sweep can then cut between components for free or inside one along its
    Fiedler ordering.
    """
    ncomp, lab = connected_components(A, directed=False)
    if ncomp == 1:
        return np.argsort(fiedler_vector(A, seed=seed), kind="stable")
    sizes = np.bincount(lab)
    by_comp = np.argsort(lab, kind="stable")
    members = np.split(by_comp, np.cumsum(sizes)[:-1])
    order = []
    for c in np.argsort(-sizes, kind="stable"):
        idx = members[c]
        if len(idx) > 2:
            idx = idx[np.argsort(fiedler_vector(A[idx][:, idx], seed=seed), kind="stable")]
        order.append(idx)
    return np.concatenate(order)


def _entropy(counts):
    """Row-wise Shannon entropy (bits) of a [K, C] count matrix."""
    totals = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    plogp = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -plogp.sum(axis=1)


def sweep_scores(A, order, labels, label_mask, num_classes):
    """Conductance and information gain for every prefix cut S = order[:k].

    Returns (phi, ig), each of length n + 1 and indexed by prefix size k.
    """
    n = A.shape[0]
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)

    # Edge (u, v) is cut exactly when min(rank) < k <= max(rank).
    U = sp.triu(A, k=1).tocoo()
    lo = np.minimum(rank[U.row], rank[U.col])
    hi = np.maximum(rank[U.row], rank[U.col])
    diff = np.zeros(n + 2)
    np.add.at(diff, lo + 1, U.data)
    np.add.at(diff, hi + 1, -U.data)
    cut = np.cumsum(diff)[: n + 1]

    deg = np.asarray(A.sum(axis=1)).ravel()
    vol = np.concatenate([[0.0], np.cumsum(deg[order])])
    denom = np.minimum(vol, vol[-1] - vol)
    phi = np.divide(cut, denom, out=np.zeros(n + 1), where=denom > 0)

    onehot = np.zeros((n, num_classes))
    lab = label_mask[order]
    onehot[np.nonzero(lab)[0], labels[order][lab]] = 1.0
    left = np.vstack([np.zeros((1, num_classes)), np.cumsum(onehot, axis=0)])
    total = left[-1]
    n_lab = total.sum()
    if n_lab == 0:
        return phi, np.zeros(n + 1)
    right = total[None, :] - left
    w_left = left.sum(axis=1) / n_lab
    ig = _entropy(total[None, :])[0] - w_left * _entropy(left) - (1 - w_left) * _entropy(right)
    return phi, ig


def best_bisection(A, labels, label_mask, num_classes, gamma, lam, frac=0.5,
                   imbalance=0.2, normalize_ig=True, seed=0):
    """Split the nodes of A into (left, right) local index arrays, with the left
    side holding roughly `frac` of the nodes (within +-`imbalance` relative)."""
    n = A.shape[0]
    order = spectral_order(A, seed=seed)
    phi, ig = sweep_scores(A, order, labels, label_mask, num_classes)
    if normalize_ig and num_classes > 1:
        ig = ig / np.log2(num_classes)
    obj = gamma * phi - lam * ig

    k = np.arange(n + 1)
    best = None
    # The Fiedler vector's sign is arbitrary, so the prefix may be either side.
    for prefix_is_left, f in ((True, frac), (False, 1.0 - frac)):
        target = f * n
        lo = max(1, int(np.floor(target * (1 - imbalance))))
        hi = min(n - 1, int(np.ceil(target * (1 + imbalance))))
        if lo > hi:
            lo = hi = min(max(1, int(round(target))), n - 1)
        cand = k[lo:hi + 1]
        # Ties (e.g. gamma = lambda = 0) go to the cut closest to the target size.
        i = np.lexsort((np.abs(cand - target), np.round(obj[cand], 12)))[0]
        score = (round(obj[cand[i]], 12), abs(cand[i] - target))
        if best is None or score < best[0]:
            best = (score, cand[i], prefix_is_left)

    _, kk, prefix_is_left = best
    prefix, suffix = order[:kk], order[kk:]
    return (prefix, suffix) if prefix_is_left else (suffix, prefix)


def spectral_partition(edge_index, num_nodes, labels, label_mask, num_parts,
                       gamma=1.0, lam=0.0, imbalance=0.25, normalize_ig=True, seed=0):
    """Recursive Fiedler bisection into `num_parts` clusters.

    `imbalance` bounds the final cluster sizes to about (1 +- imbalance) times
    the ideal size. Like METIS's initial partitioning, the per-bisection
    tolerance is shrunk so it compounds over the ceil(log2(num_parts)) levels
    to at most that total.

    Returns an int array of length num_nodes giving each node's cluster id.
    """
    levels = int(np.ceil(np.log2(num_parts))) if num_parts > 1 else 1
    level_imbalance = (1 + imbalance) ** (1 / levels) - 1

    A = to_csr(edge_index, num_nodes)
    labels = np.asarray(labels).astype(np.int64)
    label_mask = np.asarray(label_mask).astype(bool)
    num_classes = int(labels[label_mask].max()) + 1 if label_mask.any() else 1
    labels = np.where(label_mask, labels, 0)

    parts = np.zeros(num_nodes, dtype=np.int64)
    next_id = 0
    stack = [(np.arange(num_nodes), num_parts)]
    while stack:
        nodes, k = stack.pop()
        if k == 1 or len(nodes) < 2:
            parts[nodes] = next_id
            next_id += 1
            continue
        k_left = k // 2
        left, right = best_bisection(
            A[nodes][:, nodes], labels[nodes], label_mask[nodes], num_classes,
            gamma, lam, frac=k_left / k, imbalance=level_imbalance,
            normalize_ig=normalize_ig, seed=seed,
        )
        stack.append((nodes[right], k - k_left))
        stack.append((nodes[left], k_left))
    return parts


def objective_grid(gammas, lambdas):
    """Distinct (gamma, lambda) pairs. With gamma = 0 the objective is just
    -lambda * IG, whose argmin depends only on the sign of lambda, so those
    lambdas collapse to -1, 0, 1."""
    grid = []
    for g in gammas:
        for lam in lambdas:
            pair = (float(g), float(np.sign(lam)) if g == 0 else float(lam))
            if pair not in grid:
                grid.append(pair)
    return grid


def metis_partition(edge_index, num_nodes, num_parts, seed=0):
    """METIS k-way partition (the original Cluster-GCN partitioner)."""
    try:
        import pymetis
    except ImportError as e:
        raise ImportError("METIS baseline needs `pip install pymetis` "
                          "(no Windows build; use WSL/Linux)") from e
    A = to_csr(edge_index, num_nodes)
    opts = pymetis.Options(seed=seed)
    _, membership = pymetis.part_graph(
        num_parts, xadj=A.indptr, adjncy=A.indices, options=opts
    )
    return np.asarray(membership, dtype=np.int64)


def partition_stats(edge_index, num_nodes, parts, labels, label_mask):
    """Summary metrics for a partition: size spread, fraction of edges kept
    inside clusters, mean conductance, and size-weighted label entropy."""
    A = to_csr(edge_index, num_nodes)
    labels = np.asarray(labels).astype(np.int64)
    label_mask = np.asarray(label_mask).astype(bool)
    num_classes = int(labels.max()) + 1
    k = int(parts.max()) + 1

    U = sp.triu(A, k=1).tocoo()
    same = parts[U.row] == parts[U.col]
    deg = np.asarray(A.sum(axis=1)).ravel()
    vol = np.bincount(parts, weights=deg, minlength=k)
    internal = np.bincount(parts[U.row][same], minlength=k) * 2.0
    cut = vol - internal
    denom = np.minimum(vol, vol.sum() - vol)
    cond = np.divide(cut, denom, out=np.zeros(k), where=denom > 0)

    counts = np.zeros((k, num_classes))
    np.add.at(counts, (parts[label_mask], labels[label_mask]), 1.0)
    w = counts.sum(axis=1) / max(counts.sum(), 1.0)
    sizes = np.bincount(parts, minlength=k)
    return {
        "num_parts": k,
        "min_size": int(sizes.min()),
        "max_size": int(sizes.max()),
        "edge_within_frac": float(same.mean()) if len(same) else 1.0,
        "mean_conductance": float(cond.mean()),
        "label_entropy": float((w * _entropy(counts)).sum()),
    }
