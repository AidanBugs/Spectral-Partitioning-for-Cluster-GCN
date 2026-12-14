"""Compare full-batch GCN and METIS Cluster-GCN against spectral partitions
minimizing gamma * phi(S) - lambda * IG(S) / log2(C), over GCN depths.

Each partition is computed once and then reused for every depth and seed.
Partitions are also cached on disk (they don't depend on the model), so later
sweeps skip recomputing them. Delete the cache folder after changing the
partitioning code."""

import argparse
import csv
import os
import time

import numpy as np
import torch

from make_results import write_results_md
from spcgcn.data import load_dataset
from spcgcn.partition import metis_partition, objective_grid, partition_stats, spectral_partition
from spcgcn.train import train_cluster_gcn


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["roman-empire", "pubmed"])
    p.add_argument("--data-root", default="data")
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=["full", "metis", "spectral"])
    p.add_argument("--gammas", nargs="+", type=float, default=[0.0, 1.0])
    p.add_argument("--lambdas", nargs="+", type=float, default=[-1.0, -0.5, 0.0, 0.5, 1.0])
    p.add_argument("--num-parts", type=int, default=32)
    p.add_argument("--clusters-per-batch", type=int, default=4)
    p.add_argument("--imbalance", type=float, default=0.25,
                   help="allowed relative deviation of final cluster sizes from the ideal size")
    p.add_argument("--raw-ig", action="store_true",
                   help="use IG in bits instead of dividing it by log2(num_classes)")
    p.add_argument("--layers", nargs="+", type=int, default=[2, 3, 4])
    p.add_argument("--no-skip", action="store_true", help="plain GCN without the self/skip path")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--partition-cache", default="results/partitions",
                   help="folder for cached partitions; empty string disables caching")
    p.add_argument("--out", default="results/results.csv")
    p.add_argument("--results-md", default="results.md")
    return p.parse_args()


def cached(args, name, key, compute):
    """Return (parts, seconds), loading from / saving to the partition cache.
    `seconds` is always the original compute time, not the load time."""
    path = None
    if args.partition_cache:
        os.makedirs(args.partition_cache, exist_ok=True)
        path = os.path.join(args.partition_cache,
                            f"{name}_split{args.split}_k{args.num_parts}_{key}.npz")
        if os.path.exists(path):
            f = np.load(path)
            return f["parts"], float(f["seconds"])
    t0 = time.perf_counter()
    parts = compute()
    seconds = time.perf_counter() - t0
    if path:
        np.savez(path, parts=parts, seconds=seconds)
    return parts, seconds


def partitions(args, name, data):
    """Yield (method, gamma, lambda, parts, seconds) for every configured partitioner."""
    ei = data["edge_index"].numpy()
    n = data["x"].size(0)
    if "full" in args.methods:
        yield "full", None, None, np.zeros(n, dtype=np.int64), 0.0
    if "metis" in args.methods:
        parts, sec = cached(args, name, "metis", lambda: metis_partition(ei, n, args.num_parts))
        yield "metis", None, None, parts, sec
    if "spectral" in args.methods:
        y, train = data["y"].numpy(), data["train_mask"].numpy()
        for gamma, lam in objective_grid(args.gammas, args.lambdas):
            key = f"spectral_eps{args.imbalance:g}_g{gamma:g}_l{lam:g}{'_rawig' if args.raw_ig else ''}"
            parts, sec = cached(args, name, key, lambda: spectral_partition(
                ei, n, y, train, args.num_parts, gamma=gamma, lam=lam,
                imbalance=args.imbalance, normalize_ig=not args.raw_ig))
            yield "spectral", gamma, lam, parts, sec


def main():
    args = get_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # `k` rather than `num_parts`, which partition_stats reports per partitioner (1 for full-batch).
    settings = {"k": args.num_parts}
    settings.update({k: getattr(args, k) for k in
                     ("clusters_per_batch", "imbalance", "hidden", "epochs", "split")})
    settings["skip"] = not args.no_skip
    settings["device"] = (torch.cuda.get_device_name(args.device)
                          if args.device.startswith("cuda") else "CPU")
    rows = []
    for name in args.datasets:
        data = load_dataset(name, args.data_root, args.split)
        ei, n = data["edge_index"].numpy(), data["x"].size(0)
        y, train = data["y"].numpy(), data["train_mask"].numpy()
        for method, gamma, lam, parts, part_time in partitions(args, name, data):
            stats = partition_stats(ei, n, parts, y, train)
            for layers in args.layers:
                accs = []
                for seed in args.seeds:
                    res = train_cluster_gcn(
                        data, parts, num_layers=layers, hidden=args.hidden,
                        dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
                        epochs=args.epochs, clusters_per_batch=args.clusters_per_batch,
                        seed=seed, device=args.device, skip=not args.no_skip,
                    )
                    accs.append(res["test_acc"])
                    rows.append({"dataset": name, "method": method, "gamma": gamma, "lambda": lam,
                                 "layers": layers, "seed": seed, "num_nodes": n,
                                 "partition_time": part_time, **settings, **stats, **res})
                print(f"{name:14s} {method:8s} gamma={gamma} lambda={lam} layers={layers} "
                      f"test={np.mean(accs):.4f}+-{np.std(accs):.4f} "
                      f"within={stats['edge_within_frac']:.3f} H={stats['label_entropy']:.3f} "
                      f"part_time={part_time:.1f}s", flush=True)

                with open(args.out, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                write_results_md(args.out, args.results_md, args.layers,
                                 objective_grid(args.gammas, args.lambdas))


if __name__ == "__main__":
    main()
