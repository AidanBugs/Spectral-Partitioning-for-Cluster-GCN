# Spectral-Partitioning-for-Cluster-GCN
## Research Question
Cluster GCN [link](https://arxiv.org/abs/1905.07953) is an algorithm designed to train GCN models on large data sets in an efficient way while minimizing the memory requirements through splitting the graph into strongly connected clusters. Cluster GCN does this by a graph partitioning method called METIS which primarily aims to minimize weight across the cut edges. 

Our research interjects by adding a term to incorporate information gain into the clusters, now allowing us to ask: Can information gain boost accuracy on low layer GCN’s while maintaining the training speedups of Cluster GCN?
Implementation & Data
We will do this by combining the ideas from our original proposal with concepts suggested from Willis and Dr Tom to use the Fiedler vector to help determine where to make our vertex cut. Define our objective function as: 

$$\min_{S \subset V} \; \gamma \, \phi(S) - \lambda \, \frac{IG(S)}{\log_2 C}$$

Where $IG(S)$ is still standard information gain with Shannon's entropy, $C$ is the number of classes, and let $\phi(S) = \frac{\text{cut}(S, \bar{S})}{\min(\text{vol}(S), \text{vol}(\bar{S}))}$, $\gamma \in \{0, 1\}$, $\lambda \in \{-1, -0.5, 0, 0.5, 1\}$, thus looking at the tradeoff between information gain and the conductance of a cut and different weights on these two terms. Since $IG(S) \le H(Y) \le \log_2 C$, dividing by $\log_2 C$ scales information gain to $[0, 1]$, the same range as $\phi(S)$, so neither term dominates just because of its units and $\lambda$ means the same thing across datasets with different numbers of classes. The reason for some negative $\lambda$ is to see if there is benefit to high vs low information gain on different systems that lean more heterophilous vs homophilious. 

We get $k$ clusters by recursive bisection: sort the vertices of each piece by its Fiedler vector and choose the cut point along that ordering that minimizes the objective above. Each cut may deviate from an even split by some allowance $\epsilon_\ell$, which is the room the objective has to choose a better cut. Since these deviations compound over $L = \lceil \log_2 k \rceil$ levels, we follow METIS and shrink the per-level allowance so the final cluster sizes stay within $(1 \pm \epsilon)$ of the ideal $|V|/k$:

$$\epsilon_\ell = (1 + \epsilon)^{1/L} - 1$$

We use $\epsilon = 0.25$ (about $4.6\%$ per cut for $k = 32$). METIS itself keeps clusters within $3\%$, but a tolerance that tight would leave almost no choice of cut point, so every $(\gamma, \lambda)$ would give nearly the same partition.

Thus we will compare our Spectral Partitioning GCN against the Cluster-GCN model outlined in the paper on the following datasets:

| Dataset Name | Heterophilous / Homophilous |
| --- | --- |
| Roman-Empire | Heterophilous |
| Pubmed | Homophilous |
| ogbn-arxiv (very big so might skip) | Homophilous |


