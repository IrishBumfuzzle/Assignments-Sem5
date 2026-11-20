import torch
import torch.nn.functional as F

from src.part2.models import GATLayer, GCNLayer, SAGELayer, add_self_loops, symmetrize

EDGES = torch.tensor([[0, 0, 1, 1, 2, 3], [1, 2, 3, 4, 4, 4]])
N = 5


def dense_adj(edge_index, n):
    a = torch.zeros(n, n)
    a.index_put_((edge_index[1], edge_index[0]), torch.ones(edge_index.size(1)), accumulate=True)
    return a


def test_gcn_matches_dense_normalised_adjacency():
    torch.manual_seed(0)
    layer = GCNLayer(4, 3)
    x = torch.randn(N, 4)
    a = dense_adj(EDGES, N) + torch.eye(N)
    d = a.sum(1).rsqrt().diag()
    expected = d @ a @ d @ x @ layer.weight + layer.bias
    assert torch.allclose(layer(x, EDGES), expected, atol=1e-5)


def test_gcn_symmetric_graph_matches_symmetric_normalisation():
    torch.manual_seed(1)
    layer = GCNLayer(4, 3)
    x = torch.randn(N, 4)
    sym = symmetrize(EDGES, N)
    a = dense_adj(sym, N) + torch.eye(N)
    assert torch.equal(a, a.T)
    d = a.sum(1).rsqrt().diag()
    assert torch.allclose(layer(x, sym), d @ a @ d @ x @ layer.weight + layer.bias, atol=1e-5)


def test_sage_matches_dense_mean():
    torch.manual_seed(2)
    layer = SAGELayer(4, 3)
    x = torch.randn(N, 4)
    a = dense_adj(EDGES, N)
    deg = a.sum(1, keepdim=True).clamp(min=1)
    expected = x @ layer.lin_self.weight.T + layer.lin_self.bias + ((a @ x) / deg) @ layer.lin_neigh.weight.T
    assert torch.allclose(layer(x, EDGES), expected, atol=1e-5)


def test_sage_node_without_in_neighbours_gets_zero_aggregate():
    layer = SAGELayer(4, 3)
    x = torch.randn(N, 4)
    out = layer(x, EDGES)
    assert torch.allclose(out[0], layer.lin_self(x[0]), atol=1e-6)


def test_gat_matches_dense_masked_softmax_and_sums_to_one():
    torch.manual_seed(3)
    heads, head_dim = 2, 3
    layer = GATLayer(4, head_dim, heads, attn_dropout=0.0)
    x = torch.randn(N, 4)
    out, (ei, alpha) = layer(x, EDGES, return_attention=True)
    sums = torch.zeros(N, heads).index_add_(0, ei[1], alpha)
    assert torch.allclose(sums, torch.ones(N, heads), atol=1e-5)
    h = layer.lin(x).view(N, heads, head_dim)
    s_src = (h * layer.att_src).sum(-1)
    s_dst = (h * layer.att_dst).sum(-1)
    mask = (dense_adj(EDGES, N) + torch.eye(N)) > 0
    scores = F.leaky_relu(s_dst.unsqueeze(1) + s_src.unsqueeze(0), 0.2)
    scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))
    att = scores.softmax(dim=1)
    expected = torch.einsum("ijh,jhc->ihc", att, h).reshape(N, -1) + layer.bias
    assert torch.allclose(out, expected, atol=1e-5)
    assert torch.allclose(alpha, att[ei[1], ei[0]], atol=1e-5)


def test_gat_is_stable_for_large_scores():
    layer = GATLayer(4, 3, 2)
    with torch.no_grad():
        layer.att_src.mul_(1e4)
        layer.att_dst.mul_(1e4)
    out = layer(torch.randn(N, 4) * 10, EDGES)
    assert torch.isfinite(out).all()


def test_symmetrize_adds_reverse_edges_without_duplicates():
    both = torch.cat([EDGES, EDGES.flip(0)], dim=1)
    sym = symmetrize(both, N)
    assert sym.size(1) == 2 * EDGES.size(1)
    pairs = {tuple(p) for p in sym.T.tolist()}
    assert pairs == {tuple(p) for p in both.T.tolist()}


def test_add_self_loops_replaces_existing_loops():
    ei = torch.tensor([[0, 1, 1], [1, 1, 2]])
    out = add_self_loops(ei, 3)
    pairs = sorted(tuple(p) for p in out.T.tolist())
    assert pairs == [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
