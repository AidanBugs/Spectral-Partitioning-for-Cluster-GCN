# Results

Settings: clusters $k$ = 32, clusters per batch $q$ = 4, size tolerance $\epsilon$ = 0.25, skip connection = True, hidden dim = 128, epochs = 200, data split = 0, device = NVIDIA GeForce RTX 4060 Laptop GPU, seeds = [0, 1, 2].

- **Full-batch GCN**: trains on the whole graph each step (no partitioning). Reference for what Cluster-GCN's dropped edges cost; not bolded.
- **Test acc**: mean ± std over seeds, at the epoch with the best validation accuracy. Best Cluster-GCN partitioner per table in bold.
- **Partition time**: one-time cost of building the clusters. **Epoch time**: mean wall-clock time of one training epoch, excluding the first (warm-up).
- **Peak GPU mem**: max GPU memory allocated during training (worst seed), excluding full-graph evaluation. Only the current batch's subgraph is on the GPU, as in Cluster-GCN.
- **Edges kept in clusters**: share of edges with both endpoints in the same cluster (the rest are dropped unless both clusters land in the same batch).
- **Label entropy in clusters**: size-weighted mean Shannon entropy of the training labels inside each cluster. Lower means label-purer clusters.
- **Cluster sizes**: smallest–largest cluster, in nodes.
- With $\gamma = 0$ only the sign of $\lambda$ changes the partition, so that half of the grid uses $\lambda \in \{-1, 0, 1\}$.

## Roman-Empire

Ideal cluster size $|V|/k$ = 708.

### 2 layers

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full-batch GCN (reference) | 78.90 ± 0.24 | – | 0.014 | 121.2 | 100.0 | 3.772 | 22662–22662 |
| METIS (Cluster-GCN) | **80.53 ± 0.13** | 0.0 | 0.059 | 31.9 | 99.9 | 3.727 | 691–729 |
| Spectral, $\gamma=0, \lambda=-1$ | 80.40 ± 0.17 | 12.7 | 0.058 | 32.1 | 99.7 | 3.730 | 600–804 |
| Spectral, $\gamma=0, \lambda=0$ | 80.42 ± 0.06 | 15.5 | 0.061 | 30.7 | 99.7 | 3.726 | 708–709 |
| Spectral, $\gamma=0, \lambda=1$ | 80.28 ± 0.16 | 12.9 | 0.065 | 32.2 | 99.7 | 3.720 | 605–829 |
| Spectral, $\gamma=1, \lambda=-1$ | 80.53 ± 0.19 | 12.6 | 0.059 | 32.1 | 99.9 | 3.729 | 609–816 |
| Spectral, $\gamma=1, \lambda=-0.5$ | 80.53 ± 0.19 | 12.9 | 0.060 | 32.1 | 99.9 | 3.729 | 609–816 |
| Spectral, $\gamma=1, \lambda=0$ | 80.28 ± 0.27 | 13.0 | 0.060 | 30.9 | 99.9 | 3.727 | 690–727 |
| Spectral, $\gamma=1, \lambda=0.5$ | 80.49 ± 0.38 | 12.7 | 0.060 | 32.1 | 99.9 | 3.722 | 620–818 |
| Spectral, $\gamma=1, \lambda=1$ | 80.50 ± 0.27 | 12.9 | 0.061 | 32.1 | 99.9 | 3.723 | 607–818 |

### 3 layers

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full-batch GCN (reference) | 82.04 ± 0.30 | – | 0.017 | 161.2 | 100.0 | 3.772 | 22662–22662 |
| METIS (Cluster-GCN) | 84.07 ± 0.14 | 0.0 | 0.065 | 36.9 | 99.9 | 3.727 | 691–729 |
| Spectral, $\gamma=0, \lambda=-1$ | **84.20 ± 0.09** | 12.7 | 0.065 | 37.4 | 99.7 | 3.730 | 600–804 |
| Spectral, $\gamma=0, \lambda=0$ | 84.16 ± 0.48 | 15.5 | 0.064 | 35.6 | 99.7 | 3.726 | 708–709 |
| Spectral, $\gamma=0, \lambda=1$ | 83.99 ± 0.30 | 12.9 | 0.069 | 37.6 | 99.7 | 3.720 | 605–829 |
| Spectral, $\gamma=1, \lambda=-1$ | 83.93 ± 0.22 | 12.6 | 0.064 | 37.4 | 99.9 | 3.729 | 609–816 |
| Spectral, $\gamma=1, \lambda=-0.5$ | 83.93 ± 0.22 | 12.9 | 0.064 | 37.4 | 99.9 | 3.729 | 609–816 |
| Spectral, $\gamma=1, \lambda=0$ | 84.14 ± 0.03 | 13.0 | 0.063 | 35.9 | 99.9 | 3.727 | 690–727 |
| Spectral, $\gamma=1, \lambda=0.5$ | 84.19 ± 0.09 | 12.7 | 0.065 | 37.5 | 99.9 | 3.722 | 620–818 |
| Spectral, $\gamma=1, \lambda=1$ | 84.03 ± 0.12 | 12.9 | 0.065 | 37.5 | 99.9 | 3.723 | 607–818 |

### 4 layers

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full-batch GCN (reference) | 79.96 ± 0.29 | – | 0.021 | 187.9 | 100.0 | 3.772 | 22662–22662 |
| METIS (Cluster-GCN) | 83.26 ± 0.24 | 0.0 | 0.073 | 40.5 | 99.9 | 3.727 | 691–729 |
| Spectral, $\gamma=0, \lambda=-1$ | 83.22 ± 0.24 | 12.7 | 0.078 | 41.2 | 99.7 | 3.730 | 600–804 |
| Spectral, $\gamma=0, \lambda=0$ | 83.23 ± 0.12 | 15.5 | 0.071 | 39.0 | 99.7 | 3.726 | 708–709 |
| Spectral, $\gamma=0, \lambda=1$ | **83.45 ± 0.22** | 12.9 | 0.072 | 41.5 | 99.7 | 3.720 | 605–829 |
| Spectral, $\gamma=1, \lambda=-1$ | 83.20 ± 0.16 | 12.6 | 0.072 | 41.1 | 99.9 | 3.729 | 609–816 |
| Spectral, $\gamma=1, \lambda=-0.5$ | 83.20 ± 0.16 | 12.9 | 0.071 | 41.1 | 99.9 | 3.729 | 609–816 |
| Spectral, $\gamma=1, \lambda=0$ | 83.15 ± 0.27 | 13.0 | 0.073 | 39.5 | 99.9 | 3.727 | 690–727 |
| Spectral, $\gamma=1, \lambda=0.5$ | 82.67 ± 0.18 | 12.7 | 0.072 | 41.3 | 99.9 | 3.722 | 620–818 |
| Spectral, $\gamma=1, \lambda=1$ | 83.20 ± 0.08 | 12.9 | 0.072 | 41.3 | 99.9 | 3.723 | 607–818 |

## PubMed

Ideal cluster size $|V|/k$ = 616.

### 2 layers

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full-batch GCN (reference) | 89.88 ± 0.22 | – | 0.023 | 136.1 | 100.0 | 1.528 | 19717–19717 |
| METIS (Cluster-GCN) | 90.13 ± 0.21 | 0.1 | 0.065 | 35.0 | 77.8 | 0.962 | 599–634 |
| Spectral, $\gamma=0, \lambda=-1$ | **90.61 ± 0.18** | 6.4 | 0.062 | 36.5 | 64.3 | 0.999 | 505–769 |
| Spectral, $\gamma=0, \lambda=0$ | 90.26 ± 0.13 | 6.1 | 0.062 | 33.8 | 65.1 | 0.975 | 616–617 |
| Spectral, $\gamma=0, \lambda=1$ | 90.02 ± 0.16 | 5.9 | 0.062 | 35.5 | 65.3 | 0.954 | 495–764 |
| Spectral, $\gamma=1, \lambda=-1$ | 90.14 ± 0.11 | 5.9 | 0.063 | 35.2 | 65.7 | 1.009 | 508–721 |
| Spectral, $\gamma=1, \lambda=-0.5$ | 90.13 ± 0.12 | 5.9 | 0.066 | 35.0 | 65.2 | 0.995 | 540–723 |
| Spectral, $\gamma=1, \lambda=0$ | 90.20 ± 0.10 | 6.1 | 0.062 | 35.3 | 65.8 | 0.954 | 507–728 |
| Spectral, $\gamma=1, \lambda=0.5$ | 90.25 ± 0.31 | 6.0 | 0.063 | 35.0 | 66.0 | 0.946 | 504–701 |
| Spectral, $\gamma=1, \lambda=1$ | 89.99 ± 0.29 | 5.9 | 0.063 | 35.0 | 65.7 | 0.953 | 511–703 |

### 3 layers

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full-batch GCN (reference) | 89.70 ± 0.01 | – | 0.027 | 167.7 | 100.0 | 1.528 | 19717–19717 |
| METIS (Cluster-GCN) | 89.86 ± 0.18 | 0.1 | 0.072 | 39.4 | 77.8 | 0.962 | 599–634 |
| Spectral, $\gamma=0, \lambda=-1$ | 89.72 ± 0.37 | 6.4 | 0.070 | 41.4 | 64.3 | 0.999 | 505–769 |
| Spectral, $\gamma=0, \lambda=0$ | 89.86 ± 0.02 | 6.1 | 0.070 | 38.1 | 65.1 | 0.975 | 616–617 |
| Spectral, $\gamma=0, \lambda=1$ | 89.82 ± 0.55 | 5.9 | 0.070 | 40.3 | 65.3 | 0.954 | 495–764 |
| Spectral, $\gamma=1, \lambda=-1$ | 89.58 ± 0.07 | 5.9 | 0.072 | 40.0 | 65.7 | 1.009 | 508–721 |
| Spectral, $\gamma=1, \lambda=-0.5$ | **89.93 ± 0.09** | 5.9 | 0.074 | 39.8 | 65.2 | 0.995 | 540–723 |
| Spectral, $\gamma=1, \lambda=0$ | 89.74 ± 0.13 | 6.1 | 0.070 | 40.2 | 65.8 | 0.954 | 507–728 |
| Spectral, $\gamma=1, \lambda=0.5$ | 89.77 ± 0.15 | 6.0 | 0.071 | 39.7 | 66.0 | 0.946 | 504–701 |
| Spectral, $\gamma=1, \lambda=1$ | 89.72 ± 0.22 | 5.9 | 0.070 | 39.7 | 65.7 | 0.953 | 511–703 |

### 4 layers

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Peak GPU mem (MB) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full-batch GCN (reference) | 89.44 ± 0.19 | – | 0.028 | 189.8 | 100.0 | 1.528 | 19717–19717 |
| METIS (Cluster-GCN) | 89.27 ± 0.26 | 0.1 | 0.082 | 42.5 | 77.8 | 0.962 | 599–634 |
| Spectral, $\gamma=0, \lambda=-1$ | **89.57 ± 0.08** | 6.4 | 0.077 | 45.8 | 64.3 | 0.999 | 505–769 |
| Spectral, $\gamma=0, \lambda=0$ | 89.50 ± 0.12 | 6.1 | 0.077 | 41.2 | 65.1 | 0.975 | 616–617 |
| Spectral, $\gamma=0, \lambda=1$ | 89.44 ± 0.27 | 5.9 | 0.078 | 44.7 | 65.3 | 0.954 | 495–764 |
| Spectral, $\gamma=1, \lambda=-1$ | 89.26 ± 0.23 | 5.9 | 0.077 | 43.4 | 65.7 | 1.009 | 508–721 |
| Spectral, $\gamma=1, \lambda=-0.5$ | 89.49 ± 0.07 | 5.9 | 0.082 | 43.2 | 65.2 | 0.995 | 540–723 |
| Spectral, $\gamma=1, \lambda=0$ | 89.44 ± 0.19 | 6.1 | 0.078 | 43.6 | 65.8 | 0.954 | 507–728 |
| Spectral, $\gamma=1, \lambda=0.5$ | 89.39 ± 0.15 | 6.0 | 0.078 | 43.1 | 66.0 | 0.946 | 504–701 |
| Spectral, $\gamma=1, \lambda=1$ | 89.46 ± 0.21 | 5.9 | 0.079 | 43.1 | 65.7 | 0.953 | 511–703 |
