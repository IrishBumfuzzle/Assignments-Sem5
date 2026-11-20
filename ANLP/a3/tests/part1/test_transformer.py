import torch

from src.part1.models.common import FrontEnd
from src.part1.models.transformer import Transformer, rope
from tests.part1.test_common import make_inputs

TINY = dict(d_model=32, n_layers=2, n_heads=4, mlp_hidden=48)


def tiny(q_chunk=1024, seed=0):
    torch.manual_seed(seed)
    return Transformer(q_chunk=q_chunk, **TINY).eval()


def test_output_shape():
    model = tiny()
    b, q, pos, length = make_inputs(3, 12, [12, 9, 5])
    assert model(b, q, pos, length).shape == (3, 12, 27)


def test_structure():
    model = tiny()
    assert isinstance(model.front, FrontEnd)
    assert len(model.blocks) == 2


def test_causality():
    model = tiny()
    b, q, pos, length = make_inputs(2, 16, [16, 16])
    with torch.no_grad():
        base = model(b, q, pos, length)
        for t in (0, 5, 15):
            b2, q2 = b.clone(), q.clone()
            b2[:, t] = (b2[:, t] + 7) % 63
            q2[:, t] = (q2[:, t] + 3) % 19
            out = model(b2, q2, pos, length)
            assert torch.allclose(out[:, :t], base[:, :t], atol=1e-5)
            assert not torch.allclose(out[:, t:], base[:, t:], atol=1e-5)


def test_right_padding_does_not_affect_real_positions():
    model = tiny()
    b, q, pos, length = make_inputs(1, 10, [10])
    bp, qp, posp, lengthp = make_inputs(1, 16, [10])
    bp[:, :10], qp[:, :10] = b, q
    with torch.no_grad():
        short = model(b, q, pos, length)
        padded = model(bp, qp, posp, lengthp)
        bp2 = bp.clone()
        bp2[:, 10:] = 5
        padded2 = model(bp2, qp, posp, lengthp)
    assert torch.allclose(short, padded[:, :10], atol=1e-5)
    assert torch.allclose(padded[:, :10], padded2[:, :10], atol=1e-5)


def test_query_chunking_matches_unchunked():
    b, q, pos, length = make_inputs(2, 40, [40, 33])
    full = tiny(q_chunk=1024)
    chunked = tiny(q_chunk=8)
    chunked.load_state_dict(full.state_dict())
    assert 40 > 2 * 8
    with torch.no_grad():
        assert torch.allclose(full(b, q, pos, length), chunked(b, q, pos, length), atol=1e-5)


def test_chunk_boundary_not_multiple():
    b, q, pos, length = make_inputs(1, 37, [37])
    full = tiny(q_chunk=1024)
    chunked = tiny(q_chunk=10)
    chunked.load_state_dict(full.state_dict())
    with torch.no_grad():
        assert torch.allclose(full(b, q, pos, length), chunked(b, q, pos, length), atol=1e-5)


def test_rope_uses_absolute_positions():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 3, 8)
    assert torch.allclose(rope(x, torch.zeros(1, 3, dtype=torch.long)), x)
    pos = torch.tensor([[0, 4, 9]])
    assert not torch.allclose(rope(x, pos), x)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(pq, pk):
        return (rope(q, torch.tensor([[pq]])) * rope(k, torch.tensor([[pk]]))).sum()

    assert torch.allclose(score(5, 2), score(105, 102), atol=1e-4)
    assert not torch.allclose(score(5, 2), score(5, 3), atol=1e-4)


def test_cropped_window_positions_change_output():
    model = tiny()
    b, q, pos, length = make_inputs(1, 8, [20])
    with torch.no_grad():
        a = model(b, q, pos, length)
        shifted = model(b, q, pos + 6, length)
    assert not torch.allclose(a, shifted, atol=1e-5)


def test_gradient_reaches_every_parameter():
    torch.manual_seed(0)
    model = Transformer(**TINY)
    b, q, pos, length = make_inputs(2, 12, [12, 8])
    model(b, q, pos, length).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
    assert model.blocks[0].attn.qkv.weight.grad.abs().sum() > 0
    assert model.front.emb_len.weight.grad.abs().sum() > 0


def run_loss_and_grads(checkpoint):
    torch.manual_seed(0)
    model = Transformer(**TINY, checkpoint=checkpoint).train()
    b, q, pos, length = make_inputs(2, 70, [70, 50])
    loss = model(b, q, pos, length).pow(2).mean()
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}


def test_checkpoint_matches_plain():
    loss_a, grads_a = run_loss_and_grads(False)
    loss_b, grads_b = run_loss_and_grads(True)
    assert abs(loss_a - loss_b) < 1e-6
    for n in grads_a:
        assert torch.allclose(grads_a[n], grads_b[n], atol=1e-5), n


def test_flops_superlinear():
    model = tiny()
    f1, f2, f4 = model.flops(128), model.flops(256), model.flops(512)
    assert f1 < f2 < f4
    assert f4 / f2 > f2 / f1 > 2.0
    assert isinstance(f1, int)


def test_default_size_param_count():
    model = Transformer()
    n = sum(p.numel() for p in model.parameters())
    assert 5.1e6 < n < 5.4e6
    assert model.blocks[0].mlp.hidden == 768
