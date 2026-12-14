"""Render results/results.csv (from run_experiments.py) into results.md.

Configurations without results yet are listed with blank cells, so the file
doubles as a checklist while the sweep is running."""

import argparse
import os
from collections import defaultdict

import numpy as np

from spcgcn.partition import objective_grid

DATASETS = {"roman-empire": "Roman-Empire", "pubmed": "PubMed", "ogbn-arxiv": "ogbn-arxiv"}
LAYERS = [2, 3, 4]
GRID = objective_grid([0.0, 1.0], [-1.0, -0.5, 0.0, 0.5, 1.0])
SETTINGS = [("k", "clusters $k$"), ("clusters_per_batch", "clusters per batch $q$"),
            ("imbalance", "size tolerance $\\epsilon$"), ("skip", "skip connection"),
            ("hidden", "hidden dim"), ("epochs", "epochs"), ("split", "data split"),
            ("device", "device")]

HEADER = ("| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) "
          "| Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |")
DIVIDER = "| --- | --- | --- | --- | --- | --- | --- | --- |"


def read_csv(path):
    import csv

    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _num(v):
    return None if v in ("", "None", None) else float(v)


def config_key(row):
    return (row["method"], _num(row["gamma"]), _num(row["lambda"]))


def label(method, gamma, lam):
    if method == "full":
        return "Full-batch GCN (reference)"
    if method == "metis":
        return "METIS (Cluster-GCN)"
    return f"Spectral, $\\gamma={gamma:g}, \\lambda={lam:g}$"


def summarize(rows):
    acc = np.array([float(r["test_acc"]) for r in rows]) * 100
    f = lambda k: float(rows[0][k])
    return {
        "acc": acc.mean(), "acc_std": acc.std(), "n": len(rows),
        "part_time": f("partition_time"),
        "epoch_time": np.mean([float(r["epoch_time"]) for r in rows]),
        "mem": max((_num(r.get("peak_mem_mb")) or 0.0) for r in rows) or None,
        "within": f("edge_within_frac") * 100,
        "entropy": f("label_entropy"),
        "sizes": f"{int(f('min_size'))}–{int(f('max_size'))}",
    }


def table(rows, grid):
    by_config = defaultdict(list)
    for r in rows:
        by_config[config_key(r)].append(r)
    configs = [("full", None, None), ("metis", None, None)] + [("spectral", g, l) for g, l in grid]
    configs += [c for c in by_config if c not in configs]
    summaries = {c: summarize(by_config[c]) for c in configs if c in by_config}
    best = max((s["acc"] for c, s in summaries.items() if c[0] != "full"), default=None)

    lines = [HEADER, DIVIDER]
    for c in configs:
        s = summaries.get(c)
        if s is None:
            lines.append(f"| {label(*c)} | | | | | | | |")
            continue
        acc = f"{s['acc']:.2f} ± {s['acc_std']:.2f}"
        if s["acc"] == best and c[0] != "full":
            acc = f"**{acc}**"
        part_time = "–" if c[0] == "full" else f"{s['part_time']:.1f}"
        mem = f"{s['mem']:.1f}" if s["mem"] else "–"
        lines.append(f"| {label(*c)} | {acc} | {part_time} | {s['epoch_time']:.3f} | {mem} "
                     f"| {s['within']:.1f} | {s['entropy']:.3f} | {s['sizes']} |")
    return lines


def section(name, rows, layers, grid):
    lines = [f"## {DATASETS.get(name, name)}", ""]
    if rows:
        ideal = int(rows[0]["num_nodes"]) / int(rows[0]["k"])
        lines += [f"Ideal cluster size $|V|/k$ = {ideal:.0f}.", ""]
    by_layers = defaultdict(list)
    for r in rows:
        by_layers[int(r["layers"])].append(r)
    for L in layers + [L for L in sorted(by_layers) if L not in layers]:
        lines += [f"### {L} layers", ""] + table(by_layers.get(L, []), grid) + [""]
    return lines


def render(rows, layers=LAYERS, grid=GRID):
    by_dataset = defaultdict(list)
    for r in rows:
        by_dataset[r["dataset"]].append(r)
    datasets = ["roman-empire", "pubmed"] + [d for d in by_dataset if d not in ("roman-empire", "pubmed")]

    lines = ["# Results", ""]
    if rows:
        seeds = sorted({int(r["seed"]) for r in rows})
        settings = ", ".join(f"{text} = {rows[0][k]}" for k, text in SETTINGS if k in rows[0])
        lines += [f"Settings: {settings}, seeds = {seeds}.", ""]
    else:
        lines += ["No results yet. Run `python run_experiments.py`.", ""]
    lines += [
        "- **Full-batch GCN**: trains on the whole graph each step (no partitioning). "
        "Reference for what Cluster-GCN's dropped edges cost; not bolded.",
        "- **Test acc**: mean ± std over seeds, at the epoch with the best validation accuracy. "
        "Best Cluster-GCN partitioner per table in bold.",
        "- **Partition time**: one-time cost of building the clusters. "
        "**Epoch time**: mean wall-clock time of one training epoch, excluding the first (warm-up).",
        "- **Peak GPU mem**: max GPU memory allocated during training (worst seed), excluding "
        "full-graph evaluation. Only the current batch's subgraph is on the GPU, as in Cluster-GCN.",
        "- **Edges kept in clusters**: share of edges with both endpoints in the same cluster "
        "(the rest are dropped unless both clusters land in the same batch).",
        "- **Label entropy in clusters**: size-weighted mean Shannon entropy of the training "
        "labels inside each cluster. Lower means label-purer clusters.",
        "- **Cluster sizes**: smallest–largest cluster, in nodes.",
        "- With $\\gamma = 0$ only the sign of $\\lambda$ changes the partition, so that half of "
        "the grid uses $\\lambda \\in \\{-1, 0, 1\\}$.",
        "",
    ]
    for d in datasets:
        lines += section(d, by_dataset.get(d, []), list(layers), grid)
    return "\n".join(lines)


def write_results_md(csv_path="results/results.csv", out="results.md", layers=LAYERS, grid=GRID):
    with open(out, "w", encoding="utf-8") as f:
        f.write(render(read_csv(csv_path), layers, grid))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="results/results.csv")
    p.add_argument("--out", default="results.md")
    a = p.parse_args()
    write_results_md(a.csv, a.out)
