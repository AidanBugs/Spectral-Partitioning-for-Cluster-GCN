"""Plot results.md as heatmaps of each spectral (gamma, lambda) config relative to METIS.

One figure per dataset and metric, with one panel per GCN depth. Cells are colored by
the difference from METIS at that depth; grid points that were not run are hatched."""

import argparse
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

SPECTRAL = re.compile(r"\$\\gamma=(-?[\d.]+), \\lambda=(-?[\d.]+)\$")
# results.md column, name, value format, unit of the difference, scale to that unit,
# decimals of the difference, higher is better
METRICS = {
    "acc": ("Test acc (%)", "test accuracy", "{:.2f}", "pp", 1, 2, True),
    "epoch": ("Epoch time (s)", "epoch time", "{:.3f} s", "ms", 1000, 0, False),
    "mem": ("Peak GPU mem (MB)", "peak GPU memory", "{:.1f} MB", "MB", 1, 1, False),
}


def read_results(path):
    """{dataset: {layers: {config: {column: cell}}}}, config is "full", "metis" or (gamma, lambda)."""
    results = defaultdict(lambda: defaultdict(dict))
    dataset = layers = header = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("## "):
                dataset = line[3:]
            elif line.startswith("### "):
                layers = int(line.split()[1])
            elif line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if cells[0] == "Partitioner":
                    header = cells
                    continue
                if cells[0].startswith("Full-batch"):
                    config = "full"
                elif cells[0].startswith("METIS"):
                    config = "metis"
                elif m := SPECTRAL.search(cells[0]):
                    config = (float(m[1]), float(m[2]))
                else:
                    continue
                results[dataset][layers][config] = dict(zip(header, cells))
    return results


def parse_cell(text):
    """'**80.53 ± 0.13**' -> (80.53, 0.13); '0.059' -> (0.059, None); blank -> None."""
    text = text.replace("*", "").strip()
    if text in ("", "–"):
        return None
    mean, _, std = text.partition("±")
    return float(mean), float(std) if std else None


def plot(dataset, by_layers, metric, out_dir):
    column, name, value_fmt, unit, scale, decimals, higher_better = METRICS[metric]
    layers = sorted(by_layers)
    configs = {c for rows in by_layers.values() for c in rows if isinstance(c, tuple)}
    gammas = sorted({g for g, _ in configs})
    lambdas = sorted({l for _, l in configs})

    def fmt(mean, std):
        if std is None:
            return value_fmt.format(mean)
        return f"{mean:.2f} ± {std:.2f}"

    panels = []
    for L in layers:
        rows = by_layers[L]
        base = parse_cell(rows["metis"][column])
        delta = np.full((len(gammas), len(lambdas)), np.nan)
        cells = {}
        for config, row in rows.items():
            value = parse_cell(row[column]) if isinstance(config, tuple) else None
            if value is None:
                continue
            g, l = config
            i, k = gammas.index(g), lambdas.index(l)
            delta[i, k] = (value[0] - base[0]) * scale
            cells[i, k] = value
        full = parse_cell(rows["full"][column]) if "full" in rows else None
        panels.append((L, base, full, delta, cells))

    vmax = max(np.nanmax(np.abs(d)) for _, _, _, d, _ in panels) or 1.0
    norm = Normalize(-vmax, vmax)
    cmap = plt.get_cmap("RdBu" if higher_better else "RdBu_r").copy()

    fig, axes = plt.subplots(1, len(layers), figsize=(4.4 * len(layers), 3.2),
                             sharey=True, constrained_layout=True)
    for ax, (L, base, full, delta, cells) in zip(np.atleast_1d(axes), panels):
        im = ax.imshow(delta, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(gammas)):
            for k in range(len(lambdas)):
                if (i, k) not in cells:
                    ax.add_patch(Rectangle((k - 0.5, i - 0.5), 1, 1, facecolor="#f2f2f2",
                                           edgecolor="#c8c8c8", hatch="///", lw=0))
                    ax.text(k, i, "n/a", ha="center", va="center", color="#888888", fontsize=9)
                    continue
                mean, std = cells[i, k]
                d = delta[i, k]
                # Differences within one seed std are mostly noise: draw them fainter
                alpha = 0.55 if std is not None and abs(d) < std * scale else 1.0
                color = "white" if abs(d) / vmax > 0.6 else "#222222"
                ax.text(k, i - 0.12, f"{d:+.{decimals}f}", ha="center", va="center",
                        color=color, alpha=alpha, fontsize=11, fontweight="bold")
                ax.text(k, i + 0.2, fmt(mean, std), ha="center", va="center",
                        color=color, alpha=alpha, fontsize=7.5)

        ax.set_xticks(range(len(lambdas)), [f"{l:g}" for l in lambdas])
        ax.set_yticks(range(len(gammas)), [f"{g:g}" for g in gammas])
        ax.set_xticks(np.arange(-0.5, len(lambdas)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(gammas)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.set_axisbelow(False)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("λ")
        title = f"{L} layers\nMETIS: {fmt(*base)}"
        if full is not None:
            title += f"\nFull-batch GCN: {fmt(*full)}"
        ax.set_title(title, fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("γ")

    better = "higher" if higher_better else "lower"
    fig.colorbar(im, ax=axes, shrink=0.85, label=f"Δ vs METIS ({unit}, {better} is better)")
    fig.suptitle(f"{dataset}: {name} of spectral partitioning vs METIS", fontsize=12)
    path = os.path.join(out_dir, f"{dataset}_{metric}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--md", default="results.md")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for dataset, by_layers in read_results(a.md).items():
        for metric in METRICS:
            print(plot(dataset, by_layers, metric, a.out))
