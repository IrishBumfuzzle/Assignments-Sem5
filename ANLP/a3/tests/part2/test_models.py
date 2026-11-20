import pytest
import torch

from src.part2.models import BiGCN, GATLayer, MODELS, build_model, scatter_max
from tests.part2.helpers import make_batch, make_cfg, make_datasets
from torch_geometric.data import Data


def asymmetric_batch(dim=4):
    torch.manual_seed(0)
    g1 = Data(x=torch.randn(3, dim), edge_index=torch.tensor([[0, 0], [1, 2]]), y=torch.tensor([0]))
    g2 = Data(x=torch.randn(5, dim), edge_index=torch.tensor([[0, 1, 1, 3], [1, 2, 3, 4]]), y=torch.tensor([1]))
    return make_batch([g1, g2])


def test_bigcn_branches_differ_on_asymmetric_graph():
    batch = asymmetric_batch()
    model = BiGCN(4, 8, 0.0).eval()
    td = model.top_down(batch.x, batch.edge_index, batch.batch, batch.ptr)
    bu = model.bottom_up(batch.x, batch.edge_index.flip(0), batch.batch, batch.ptr)
    assert not torch.allclose(td, bu)
    td_flipped = model.top_down(batch.x, batch.edge_index.flip(0), batch.batch, batch.ptr)
    assert not torch.allclose(td, td_flipped)


def test_bigcn_branches_have_independent_parameters():
    model = BiGCN(4, 8, 0.0)
    a = model.top_down.conv1.weight
    b = model.bottom_up.conv1.weight
    assert a.data_ptr() != b.data_ptr()


def test_bigcn_root_enhancement_uses_each_graphs_own_root():
    batch = asymmetric_batch()
    model = BiGCN(4, 8, 0.0).eval()
    branch = model.top_down
    c1 = branch.conv1(batch.x, batch.edge_index)
    roots_in = batch.x[batch.ptr[:-1]]
    roots_c1 = c1[batch.ptr[:-1]]
    h = torch.relu(torch.cat([c1, roots_in[batch.batch]], dim=-1))
    c2 = branch.conv2(h, batch.edge_index)
    expected = torch.relu(torch.cat([c2, roots_c1[batch.batch]], dim=-1))
    pooled = torch.stack([expected[batch.batch == g].mean(0) for g in range(2)])
    assert torch.allclose(branch(batch.x, batch.edge_index, batch.batch, batch.ptr), pooled, atol=1e-5)
    perturbed = batch.x.clone()
    perturbed[batch.ptr[1]] += 5.0
    out_a = branch(batch.x, batch.edge_index, batch.batch, batch.ptr)
    out_b = branch(perturbed, batch.edge_index, batch.batch, batch.ptr)
    assert torch.allclose(out_a[0], out_b[0], atol=1e-6)
    assert not torch.allclose(out_a[1], out_b[1])


@pytest.mark.parametrize("name", MODELS)
def test_forward_shape_and_backward(name, tmp_path):
    cfg = make_cfg(tmp_path)
    batch = make_batch(make_datasets()["train"][:7])
    model = build_model(name, 6, cfg)
    logits = model(batch)
    assert logits.shape == (7, 2)
    torch.nn.functional.cross_entropy(logits, batch.y).backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_root_mlp_ignores_edges_and_non_root_nodes(tmp_path):
    cfg = make_cfg(tmp_path)
    batch = asymmetric_batch(6)
    model = build_model("root_mlp", 6, cfg).eval()
    base = model(batch)
    other = batch.clone()
    other.x = batch.x.clone()
    other.x[1] += 3.0
    other.edge_index = other.edge_index.flip(0)
    assert torch.allclose(model(other), base)


def test_conv_models_use_root_news_embedding_for_single_node_graphs(tmp_path):
    cfg = make_cfg(tmp_path)
    graphs = [Data(x=torch.randn(1, 6), edge_index=torch.empty(2, 0, dtype=torch.long), y=torch.tensor([0])) for _ in range(3)]
    batch = make_batch(graphs)
    for name in MODELS:
        assert build_model(name, 6, cfg)(batch).shape == (3, 2)


def test_gat_head_layout(tmp_path):
    cfg = make_cfg(tmp_path, hidden=16, gat_heads=4)
    model = build_model("gat", 6, cfg)
    assert isinstance(model.conv1, GATLayer)
    assert model.conv1.heads * model.conv1.head_dim == 16
    assert model.conv2.heads * model.conv2.head_dim == 16


def test_scatter_max_per_group():
    src = torch.tensor([[1.0, -5.0], [3.0, -1.0], [-2.0, -7.0]])
    out = scatter_max(src, torch.tensor([0, 0, 1]), 2)
    assert torch.equal(out, torch.tensor([[3.0, -1.0], [-2.0, -7.0]]))


@pytest.mark.parametrize("name", ["gcn", "sage", "gat"])
def test_undirected_flag_changes_conv_output(name, tmp_path):
    batch = asymmetric_batch(6)
    torch.manual_seed(0)
    directed = build_model(name, 6, make_cfg(tmp_path, undirected=False)).eval()
    torch.manual_seed(0)
    undirected = build_model(name, 6, make_cfg(tmp_path, undirected=True)).eval()
    assert not torch.allclose(directed(batch), undirected(batch))


def test_gat_attention_dropout_only_in_train_mode():
    layer = GATLayer(4, 3, 2, attn_dropout=0.5)
    x = torch.randn(5, 4)
    ei = torch.tensor([[0, 0, 1, 1, 2, 3], [1, 2, 3, 4, 4, 4]])
    layer.eval()
    assert torch.equal(layer(x, ei), layer(x, ei))
    layer.train()
    torch.manual_seed(0)
    a = layer(x, ei)
    b = layer(x, ei)
    assert not torch.allclose(a, b)
    layer.eval()
    assert not torch.allclose(layer(x, ei), a)
