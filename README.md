# Spectral-Partitioning-for-Cluster-GCN
## Research Question
Cluster GCN [link] is an algorithm designed to train GCN models on large data sets in an efficient way while minimizing the memory requirements through splitting the graph into strongly connected clusters. Cluster GCN does this by a graph partitioning method called METIS which primarily aims to minimize weight across the cut edges. 

Our research interjects by adding a term to incorporate information gain into the clusters, now allowing us to ask: Can information gain boost accuracy on low layer GCN’s while maintaining the training speedups of Cluster GCN?
Implementation & Data
We will do this by combining the ideas from our original proposal with concepts suggested from Willis and Dr Tom to use the Fiedler vector to help determine where to make our vertex cut. Define our objective function as: 

$$S(S)- IG(S)$$

Where $IG(S)$ is still standard information gain with Shannon's entropy and let (S)=cut(S,S') / ([vol(S), vol(S')] )$,$ {0,1}, {-1,-0.5,0,0.5,1}, thus looking at the tradeoff between information gain and the conductance of a cut and different weights on these two terms. The reason for some negative  is to see if there is benefit to high vs low information gain on different systems that lean more heterophilous vs homophilious. 

Thus we will compare our Spectral Partitioning GCN against the Cluster-GCN model outlined in the paper on the following datasets:


Dataset Name
Heterophilous / Homophilous
Roman-Empire
Heterophilous
Pubmed
Homophilous
ogbn-arxiv (very big so might skip)
Homophilous



