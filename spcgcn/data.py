"""Dataset loading. Every loader returns a dict of torch tensors:
x, y, edge_index (undirected, no self loops), train_mask, val_mask, test_mask."""

import torch


def _finish(x, y, edge_index, train, val, test):
    from torch_geometric.utils import remove_self_loops, to_undirected

    edge_index, _ = remove_self_loops(to_undirected(edge_index, num_nodes=x.size(0)))
    return {"x": x, "y": y.view(-1), "edge_index": edge_index,
            "train_mask": train.bool(), "val_mask": val.bool(), "test_mask": test.bool()}


def _split_col(mask, split):
    return mask[:, split] if mask.dim() == 2 else mask


def load_dataset(name, root="data", split=0):
    """`split` picks one of the 10 fixed splits for Roman-Empire and PubMed
    (geom-gcn splits); ogbn-arxiv has a single official split."""
    key = name.lower().replace("_", "-")
    if key == "roman-empire":
        from torch_geometric.datasets import HeterophilousGraphDataset

        d = HeterophilousGraphDataset(root, name="Roman-empire")[0]
    elif key == "pubmed":
        from torch_geometric.datasets import Planetoid

        d = Planetoid(root, name="PubMed", split="geom-gcn")[0]
    elif key == "ogbn-arxiv":
        from ogb.nodeproppred import PygNodePropPredDataset

        ds = PygNodePropPredDataset("ogbn-arxiv", root=root)
        d, idx = ds[0], ds.get_idx_split()
        n = d.num_nodes
        masks = []
        for k in ("train", "valid", "test"):
            m = torch.zeros(n, dtype=torch.bool)
            m[idx[k]] = True
            masks.append(m)
        return _finish(d.x, d.y, d.edge_index, *masks)
    else:
        raise ValueError(f"unknown dataset {name!r}")

    return _finish(d.x, d.y, d.edge_index,
                   _split_col(d.train_mask, split),
                   _split_col(d.val_mask, split),
                   _split_col(d.test_mask, split))
