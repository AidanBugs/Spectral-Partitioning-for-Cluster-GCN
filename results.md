# Results

Settings: clusters $k$ = 32, clusters per batch $q$ = 4, size tolerance $\epsilon$ = 0.25, GCN layers = 2, hidden dim = 128, epochs = 200, data split = 0, device = NVIDIA GeForce RTX 4060 Laptop GPU, seeds = [0, 1, 2].

- **Test acc**: mean ± std over seeds, at the epoch with the best validation accuracy. Best per dataset in bold.
- **Partition time**: one-time cost of building the clusters. **Epoch time**: mean wall-clock time of one Cluster-GCN training epoch.
- **Peak GPU mem**: max GPU memory allocated during training (worst seed), excluding full-graph evaluation. Only the current batch's subgraph is on the GPU, as in Cluster-GCN.
- **Edges kept in clusters**: share of edges with both endpoints in the same cluster (the rest are dropped unless both clusters land in the same batch).
- **Label entropy in clusters**: size-weighted mean Shannon entropy of the training labels inside each cluster. Lower means label-purer clusters.
- **Cluster sizes**: smallest–largest cluster, in nodes.

## Roman-Empire

Ideal cluster size $|V|/k$ = 708.

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| METIS (Cluster-GCN) | 47.62 ± 0.10 | 0.0 | 0.075 | 31.5 | 99.9 | 3.727 | 691–729 |
| Spectral, $\gamma=0, \lambda=-1$ | 47.90 ± 0.19 | 56.7 | 0.061 | 32.0 | 99.2 | 3.738 | 611–817 |
| Spectral, $\gamma=0, \lambda=-0.5$ | 47.90 ± 0.19 | 56.6 | 0.062 | 32.0 | 99.2 | 3.738 | 611–817 |
| Spectral, $\gamma=0, \lambda=0$ | 47.89 ± 0.23 | 59.7 | 0.074 | 31.4 | 99.3 | 3.733 | 708–709 |
| Spectral, $\gamma=0, \lambda=0.5$ | 47.91 ± 0.16 | 54.8 | 0.067 | 32.1 | 99.4 | 3.728 | 600–825 |
| Spectral, $\gamma=0, \lambda=1$ | 47.91 ± 0.16 | 56.2 | 0.063 | 32.1 | 99.4 | 3.728 | 600–825 |
| Spectral, $\gamma=1, \lambda=-1$ | 47.52 ± 0.25 | 55.0 | 0.063 | 31.9 | 99.4 | 3.736 | 610–807 |
| Spectral, $\gamma=1, \lambda=-0.5$ | 47.88 ± 0.10 | 55.5 | 0.055 | 31.7 | 99.6 | 3.734 | 619–773 |
| Spectral, $\gamma=1, \lambda=0$ | 47.77 ± 0.07 | 49.3 | 0.066 | 31.5 | 99.6 | 3.734 | 673–771 |
| Spectral, $\gamma=1, \lambda=0.5$ | **47.93 ± 0.08** | 60.2 | 0.062 | 33.2 | 99.4 | 3.731 | 602–845 |
| Spectral, $\gamma=1, \lambda=1$ | 47.59 ± 0.07 | 59.1 | 0.051 | 33.2 | 99.4 | 3.730 | 602–845 |

## PubMed

Ideal cluster size $|V|/k$ = 616.

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| METIS (Cluster-GCN) | 88.86 ± 0.17 | 0.0 | 0.058 | 33.5 | 77.8 | 0.962 | 599–634 |
| Spectral, $\gamma=0, \lambda=-1$ | 89.02 ± 0.11 | 0.5 | 0.056 | 34.5 | 61.3 | 1.068 | 515–767 |
| Spectral, $\gamma=0, \lambda=-0.5$ | 89.05 ± 0.12 | 0.5 | 0.056 | 34.5 | 61.3 | 1.068 | 515–767 |
| Spectral, $\gamma=0, \lambda=0$ | 88.85 ± 0.26 | 0.5 | 0.055 | 33.3 | 61.4 | 1.036 | 616–617 |
| Spectral, $\gamma=0, \lambda=0.5$ | 88.91 ± 0.14 | 0.5 | 0.057 | 34.7 | 62.5 | 1.051 | 509–758 |
| Spectral, $\gamma=0, \lambda=1$ | 88.81 ± 0.15 | 0.5 | 0.058 | 34.7 | 62.5 | 1.051 | 509–758 |
| Spectral, $\gamma=1, \lambda=-1$ | 89.00 ± 0.20 | 0.5 | 0.059 | 34.2 | 60.5 | 1.098 | 508–736 |
| Spectral, $\gamma=1, \lambda=-0.5$ | 88.78 ± 0.12 | 0.5 | 0.065 | 34.1 | 62.7 | 1.077 | 542–739 |
| Spectral, $\gamma=1, \lambda=0$ | 88.99 ± 0.08 | 0.5 | 0.054 | 34.4 | 64.5 | 1.018 | 515–732 |
| Spectral, $\gamma=1, \lambda=0.5$ | 88.83 ± 0.19 | 0.5 | 0.057 | 34.3 | 64.0 | 1.017 | 511–710 |
| Spectral, $\gamma=1, \lambda=1$ | **89.21 ± 0.18** | 0.5 | 0.055 | 34.2 | 63.2 | 1.020 | 493–710 |
