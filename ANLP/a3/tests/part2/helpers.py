import torch
from torch_geometric.data import Batch, Data

CFG_TRAIN = dict(
    lr=0.01, weight_decay=0.0, epochs=12, batch_size=16, hidden=16, dropout=0.2, attn_dropout=0.2, gat_heads=2, undirected=True
)


def make_cfg(tmp_path, **overrides):
    train = {**CFG_TRAIN, **overrides}
    return {
        "data_root": str(tmp_path / "data"),
        "dataset": "gossipcop",
        "output_dir": str(tmp_path / "output"),
        "results_dir": str(tmp_path / "results"),
        "seeds": [0, 1],
        "comparison": {"feature": "bert", "models": ["root_mlp", "gcn", "sage", "gat", "bigcn"]},
        "ablation": {"model": "sage", "features": ["profile", "spacy", "bert", "content"]},
        "wandb_project": "test",
        "train": train,
    }


def make_graph(rng, label, dim):
    n = int(torch.randint(2, 7, (1,), generator=rng))
    x = torch.randn(n, dim, generator=rng)
    x[0, 0] += 3.0 * (2 * label - 1)
    src = torch.randint(0, n, (n - 1,), generator=rng)
    dst = torch.arange(1, n)
    edge_index = torch.stack([torch.minimum(src, dst - 1), dst])
    return Data(x=x, edge_index=edge_index, y=torch.tensor([label]))


def make_datasets(dim=6, sizes=(40, 20, 40), seed=0):
    rng = torch.Generator().manual_seed(seed)
    out = {}
    for split, size in zip(("train", "val", "test"), sizes):
        out[split] = [make_graph(rng, i % 2, dim) for i in range(size)]
    return out


def make_batch(graphs):
    return Batch.from_data_list(graphs)
