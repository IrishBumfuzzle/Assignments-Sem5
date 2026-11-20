import torch
import torch.nn.functional as F

from src.part1.models.common import FrontEnd
from src.part1.models.deltanet import (
    DeltaNet,
    DeltaNetBlock,
    DeltaNetMixer,
    delta_rule_chunkwise,
    delta_rule_recurrent,
)
from tests.part1.test_common import make_inputs

TINY = dict(d_model=32, n_layers=2, n_heads=2, mlp_hidden=48)


def tiny(seed=0, **kw):
    torch.manual_seed(seed)
    return DeltaNet(**TINY, **kw).eval()


def delta_inputs(B, H, T, D, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(B, H, T, D, generator=g), dim=-1)
    k = F.normalize(torch.randn(B, H, T, D, generator=g), dim=-1)
    v = torch.randn(B, H, T, D, generator=g)
    beta = torch.rand(B, H, T, generator=g)
    return q, k, v, beta


def test_chunkwise_matches_recurrent_ragged_final_chunk():
    args = delta_inputs(2, 3, 150, 8)
    assert torch.allclose(delta_rule_chunkwise(*args), delta_rule_recurrent(*args), atol=1e-4)


def test_chunkwise_matches_recurrent_edge_lengths():
    for T in (1, 7, 64, 65, 128):
        args = delta_inputs(2, 2, T, 6, seed=T)
        assert torch.allclose(delta_rule_chunkwise(*args), delta_rule_recurrent(*args), atol=1e-4), T


def test_chunkwise_small_chunk_carries_state():
    args = delta_inputs(2, 2, 50, 6)
    ref = delta_rule_recurrent(*args)
    for chunk in (4, 7, 16):
        assert torch.allclose(delta_rule_chunkwise(*args, chunk=chunk), ref, atol=1e-4), chunk


def test_chunkwise_default_head_dim():
    args = delta_inputs(1, 2, 150, 64)
    assert torch.allclose(delta_rule_chunkwise(*args), delta_rule_recurrent(*args), atol=1e-4)


def test_chunkwise_gradients_match_recurrent():
    ref_args = [t.clone().requires_grad_() for t in delta_inputs(2, 2, 90, 6)]
    new_args = [t.clone().requires_grad_() for t in delta_inputs(2, 2, 90, 6)]
    w = torch.randn(2, 2, 90, 6)
    (delta_rule_recurrent(*ref_args) * w).sum().backward()
    (delta_rule_chunkwise(*new_args, chunk=16) * w).sum().backward()
    for r, n in zip(ref_args, new_args):
        assert torch.allclose(r.grad, n.grad, atol=1e-3, rtol=1e-3)


def test_delta_rule_overwrites_association():
    D = 4
    k = torch.zeros(1, 1, 3, D)
    k[..., 0] = 1.0
    v = torch.zeros(1, 1, 3, D)
    v[:, :, 0, 1] = 1.0
    v[:, :, 1, 2] = 1.0
    q = k.clone()
    beta = torch.ones(1, 1, 3)
    out = delta_rule_chunkwise(q, k, v, beta)
    assert torch.allclose(out[0, 0, 0], v[0, 0, 0], atol=1e-6)
    assert torch.allclose(out[0, 0, 1], v[0, 0, 1], atol=1e-6)
    assert torch.allclose(out[0, 0, 2], torch.zeros(D), atol=1e-6)


def test_padding_rows_do_not_change_outputs():
    q, k, v, beta = delta_inputs(1, 2, 70, 6)
    full = delta_rule_chunkwise(q, k, v, beta)
    assert torch.allclose(delta_rule_chunkwise(q[:, :, :50], k[:, :, :50], v[:, :, :50], beta[:, :, :50]), full[:, :, :50], atol=1e-5)


def test_delta_rule_is_float32_under_autocast():
    args = delta_inputs(2, 2, 150, 8)
    ref = delta_rule_recurrent(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = delta_rule_chunkwise(*args)
        out_ref = delta_rule_recurrent(*args)
    for o in (out, out_ref):
        assert o.dtype == torch.float32
        assert torch.allclose(o, ref, atol=1e-4)


def test_mixer_scan_runs_float32_under_autocast():
    torch.manual_seed(0)
    m = DeltaNetMixer(32, n_heads=2).eval()
    x = torch.randn(2, 150, 32)
    with torch.no_grad():
        full = m(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = m(x)
    assert torch.allclose(low.float(), full, atol=0.05 * full.abs().max().item())


def test_mixer_matches_manual_reference():
    torch.manual_seed(0)
    m = DeltaNetMixer(16, n_heads=2).eval()
    x = torch.randn(2, 70, 16)
    B, T, H, D = 2, 70, 2, 8
    with torch.no_grad():
        q, k, v = (F.silu(c(p(x))) for c, p in ((m.q_conv, m.q_proj), (m.k_conv, m.k_proj), (m.v_conv, m.v_proj)))
        q, k, v = (t.reshape(B, T, H, D).transpose(1, 2) for t in (q, k, v))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = torch.sigmoid(m.beta_proj(x)).transpose(1, 2)
        o = delta_rule_recurrent(q, k, v, beta).transpose(1, 2)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * m.norm.weight
        expected = m.o_proj(o.reshape(B, T, 16))
        assert torch.allclose(m(x), expected, atol=1e-4)


def test_mixer_structure():
    m = DeltaNetMixer(64)
    assert m.n_heads == 4 and m.d_head == 16 and m.norm.weight.shape == (16,)
    assert m.q_proj.bias is None and m.k_proj.bias is None and m.v_proj.bias is None
    assert m.beta_proj.weight.shape == (4, 64) and m.o_proj.bias is None
    assert m.q_conv.kernel == m.k_conv.kernel == m.v_conv.kernel == 4


def test_block_is_two_pre_norm_residual_sublayers():
    torch.manual_seed(0)
    blk = DeltaNetBlock(16, n_heads=2, mlp_hidden=24).eval()
    x = torch.randn(2, 10, 16)
    with torch.no_grad():
        h = x + blk.mixer(blk.norm1(x))
        assert torch.allclose(blk(x), h + blk.mlp(blk.norm2(h)), atol=1e-6)


def test_output_shape_and_structure():
    model = tiny()
    b, q, pos, length = make_inputs(3, 12, [12, 9, 5])
    assert model(b, q, pos, length).shape == (3, 12, 27)
    assert isinstance(model.front, FrontEnd)
    assert len(model.blocks) == 2


def test_causality_across_chunk_boundary():
    model = tiny()
    T = 80
    b, q, pos, length = make_inputs(2, T, [T, T])
    with torch.no_grad():
        base = model(b, q, pos, length)
        for t in (0, 5, 63, 64, 79):
            b2, q2 = b.clone(), q.clone()
            b2[:, t] = (b2[:, t] + 7) % 63
            q2[:, t] = (q2[:, t] + 3) % 19
            out = model(b2, q2, pos, length)
            assert torch.allclose(out[:, :t], base[:, :t], atol=1e-5)
            assert not torch.allclose(out[:, t:], base[:, t:], atol=1e-6)


def test_right_padding_does_not_affect_real_positions():
    model = tiny()
    b, q, pos, length = make_inputs(1, 10, [10])
    bp, qp, posp, lengthp = make_inputs(1, 16, [10])
    bp[:, :10], qp[:, :10] = b, q
    with torch.no_grad():
        short = model(b, q, pos, length)
        padded = model(bp, qp, posp, lengthp)
    assert torch.allclose(short, padded[:, :10], atol=1e-5)


def test_gradient_reaches_every_parameter():
    torch.manual_seed(0)
    model = DeltaNet(**TINY)
    b, q, pos, length = make_inputs(2, 12, [12, 8])
    model(b, q, pos, length).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
    assert model.blocks[0].mixer.beta_proj.weight.grad.abs().sum() > 0
    assert model.blocks[0].mixer.k_proj.weight.grad.abs().sum() > 0
    assert model.front.emb_len.weight.grad.abs().sum() > 0


def run_loss_and_grads(checkpoint):
    torch.manual_seed(0)
    model = DeltaNet(**TINY, checkpoint=checkpoint).train()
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


def test_flops_linear_in_length():
    model = tiny()
    f1, f2 = model.flops(128), model.flops(256)
    assert isinstance(f1, int)
    assert abs(f2 / f1 - 2.0) < 1e-9


def test_default_size_param_count():
    model = DeltaNet()
    n = sum(p.numel() for p in model.parameters())
    assert 5.3e6 < n < 5.5e6
    assert len(model.blocks) == 6 and model.blocks[0].mlp.hidden == 768
