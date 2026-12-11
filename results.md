# Results

No results yet. Run `python run_experiments.py`.

- **Test acc**: mean ± std over seeds, at the epoch with the best validation accuracy. Best per dataset in bold.
- **Partition time**: one-time cost of building the clusters. **Epoch time**: mean wall-clock time of one Cluster-GCN training epoch.
- **Edges kept in clusters**: share of edges with both endpoints in the same cluster (the rest are dropped unless both clusters land in the same batch).
- **Label entropy in clusters**: size-weighted mean Shannon entropy of the training labels inside each cluster. Lower means label-purer clusters.
- **Cluster sizes**: smallest–largest cluster, in nodes.

## Roman-Empire

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- |
| METIS (Cluster-GCN) | | | | | | |
| Spectral, $\gamma=0, \lambda=-1$ | | | | | | |
| Spectral, $\gamma=0, \lambda=-0.5$ | | | | | | |
| Spectral, $\gamma=0, \lambda=0$ | | | | | | |
| Spectral, $\gamma=0, \lambda=0.5$ | | | | | | |
| Spectral, $\gamma=0, \lambda=1$ | | | | | | |
| Spectral, $\gamma=1, \lambda=-1$ | | | | | | |
| Spectral, $\gamma=1, \lambda=-0.5$ | | | | | | |
| Spectral, $\gamma=1, \lambda=0$ | | | | | | |
| Spectral, $\gamma=1, \lambda=0.5$ | | | | | | |
| Spectral, $\gamma=1, \lambda=1$ | | | | | | |

## PubMed

| Partitioner | Test acc (%) | Partition time (s) | Epoch time (s) | Edges kept in clusters (%) | Label entropy in clusters (bits) | Cluster sizes |
| --- | --- | --- | --- | --- | --- | --- |
| METIS (Cluster-GCN) | | | | | | |
| Spectral, $\gamma=0, \lambda=-1$ | | | | | | |
| Spectral, $\gamma=0, \lambda=-0.5$ | | | | | | |
| Spectral, $\gamma=0, \lambda=0$ | | | | | | |
| Spectral, $\gamma=0, \lambda=0.5$ | | | | | | |
| Spectral, $\gamma=0, \lambda=1$ | | | | | | |
| Spectral, $\gamma=1, \lambda=-1$ | | | | | | |
| Spectral, $\gamma=1, \lambda=-0.5$ | | | | | | |
| Spectral, $\gamma=1, \lambda=0$ | | | | | | |
| Spectral, $\gamma=1, \lambda=0.5$ | | | | | | |
| Spectral, $\gamma=1, \lambda=1$ | | | | | | |
