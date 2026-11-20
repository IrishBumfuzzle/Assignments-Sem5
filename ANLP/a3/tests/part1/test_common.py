import math

import torch

from src.part1.models.common import CausalConv1d, FrontEnd, Head, RMSNorm, SwiGLU, sinusoidal


def make_inputs(B, T, lengths, seed=0):
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, 63, (B, T), generator=g)
    q = torch.randint(0, 19, (B, T), generator=g)
    pos = torch.arange(T).unsqueeze(0).expand(B, T).contiguous()
    length = torch.tensor(lengths)
    pad = pos >= length.unsqueeze(1)
    b = b.masked_fill(pad, 63)
    q = q.masked_fill(pad, 0)
    return b, q, pos, length


def test_sinusoidal_values():
    d = 8
    out = sinusoidal(torch.tensor([0, 3]), d)
    assert out.shape == (2, d)
    assert torch.allclose(out[0], torch.tensor([0.0, 1.0] * 4))
    for i in range(d):
        freq = 10000.0 ** (-(2 * (i // 2)) / d)
        expected = math.sin(3 * freq) if i % 2 == 0 else math.cos(3 * freq)
        assert abs(out[1, i].item() - expected) < 1e-6


def test_sinusoidal_clamps_negative():
    assert torch.equal(sinusoidal(torch.tensor([-5, -1]), 8), sinusoidal(torch.tensor([0, 0]), 8))


def test_rmsnorm_unit_rms():
    x = torch.randn(3, 5, 16) * 7
    y = RMSNorm(16)(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 5), atol=1e-4)


def test_swiglu_shape_and_no_bias():
    m = SwiGLU(16, 24)
    assert m(torch.randn(2, 5, 16)).shape == (2, 5, 16)
    assert all(p.ndim == 2 for p in m.parameters())


def test_front_end_matches_formula():
    torch.manual_seed(0)
    d = 16
    fe = FrontEnd(d)
    b, q, pos, length = make_inputs(2, 7, [7, 5])
    x = fe(b, q, pos, length)
    assert x.shape == (2, 7, d)
    t, row = 2, 1
    expected = (
        fe.emb_b(b[row, t])
        + fe.emb_q(q[row, t])
        + sinusoidal(torch.tensor(t), d)
        + sinusoidal(torch.tensor(5 - 1 - t), d)
        + fe.emb_len(torch.tensor(5))
    )
    assert torch.allclose(x[row, t], expected, atol=1e-6)


def test_front_end_clamps_length_and_padding_positions():
    torch.manual_seed(0)
    d = 16
    fe = FrontEnd(d)
    b, q, pos, length = make_inputs(1, 6, [3])
    out = fe(b, q, pos, length)
    assert torch.isfinite(out).all()
    expected = (
        fe.emb_b(b[0, 5])
        + fe.emb_q(q[0, 5])
        + sinusoidal(torch.tensor(5), d)
        + sinusoidal(torch.tensor(0), d)
        + fe.emb_len(torch.tensor(3))
    )
    assert torch.allclose(out[0, 5], expected, atol=1e-6)
    long_out = fe(b, q, pos, torch.tensor([5000]))
    expected = (
        fe.emb_b(b[0, 1])
        + fe.emb_q(q[0, 1])
        + sinusoidal(torch.tensor(1), d)
        + sinusoidal(torch.tensor(5000 - 1 - 1), d)
        + fe.emb_len(torch.tensor(512))
    )
    assert torch.allclose(long_out[0, 1], expected, atol=1e-6)


def test_head_shape():
    assert Head(16)(torch.randn(2, 5, 16)).shape == (2, 5, 27)


def test_causal_conv_shape_and_causality():
    torch.manual_seed(0)
    conv = CausalConv1d(6, 4)
    x = torch.randn(2, 10, 6)
    y = conv(x)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[:, 6:] += torch.randn(2, 4, 6)
    y2 = conv(x2)
    assert torch.allclose(y[:, :6], y2[:, :6], atol=1e-6)
    assert not torch.allclose(y[:, 6:], y2[:, 6:])


def test_causal_conv_is_depthwise_with_bias():
    conv = CausalConv1d(6, 4)
    assert conv.conv.weight.shape == (6, 1, 4)
    assert conv.conv.bias is not None
    with torch.no_grad():
        conv.conv.weight.zero_()
        conv.conv.weight[:, 0, -1] = 1.0
        conv.conv.bias.zero_()
    x = torch.randn(1, 5, 6)
    assert torch.allclose(conv(x), x)
