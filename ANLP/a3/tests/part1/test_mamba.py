import math

import torch

from src.part1.models.common import FrontEnd
from src.part1.models.mamba import Mamba, MambaBlock, MambaMixer, selective_scan, selective_scan_ref
from tests.part1.test_common import make_inputs

TINY = dict(d_model=32, n_layers=2, d_state=4)


def tiny(seed=0, **kw):
    torch.manual_seed(seed)
    return Mamba(**TINY, **kw).eval()


def scan_inputs(B, T, D, N, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, D, generator=g)
    delta = torch.nn.functional.softplus(torch.randn(B, T, D, generator=g) - 1.0)
    A = -torch.arange(1, N + 1).float().repeat(D, 1) * (0.5 + torch.rand(D, 1, generator=g))
    Bm = torch.randn(B, T, N, generator=g)
    C = torch.randn(B, T, N, generator=g)
    return x, delta, A, Bm, C


def test_scan_matches_reference_non_multiple_of_chunk():
    args = scan_inputs(2, 150, 6, 4)
    assert torch.allclose(selective_scan(*args), selective_scan_ref(*args), atol=1e-4)


def test_scan_matches_reference_short_and_exact_chunk():
    for T in (1, 7, 64, 128):
        args = scan_inputs(2, T, 5, 3, seed=T)
        assert torch.allclose(selective_scan(*args), selective_scan_ref(*args), atol=1e-4), T


def test_scan_small_chunk_size_matches():
    args = scan_inputs(2, 50, 4, 3)
    assert torch.allclose(selective_scan(*args, chunk=8), selective_scan_ref(*args), atol=1e-4)


def test_scan_gradients_match_reference():
    ref_args = [t.clone().requires_grad_() for t in scan_inputs(2, 90, 4, 3)]
    new_args = [t.clone().requires_grad_() for t in scan_inputs(2, 90, 4, 3)]
    w = torch.randn(2, 90, 4)
    (selective_scan_ref(*ref_args) * w).sum().backward()
    (selective_scan(*new_args) * w).sum().backward()
    for r, n in zip(ref_args, new_args):
        assert torch.allclose(r.grad, n.grad, atol=1e-3, rtol=1e-3)


def test_scan_chunk_checkpoint_matches():
    ref_args = [t.clone().requires_grad_() for t in scan_inputs(2, 90, 4, 3)]
    new_args = [t.clone().requires_grad_() for t in scan_inputs(2, 90, 4, 3)]
    w = torch.randn(2, 90, 4)
    (selective_scan(*ref_args, chunk=16) * w).sum().backward()
    (selective_scan(*new_args, chunk=16, checkpoint_chunks=True) * w).sum().backward()
    for r, n in zip(ref_args, new_args):
        assert torch.allclose(r.grad, n.grad, atol=1e-5)


def test_scan_is_float32_under_autocast():
    args = scan_inputs(2, 150, 6, 4)
    ref = selective_scan_ref(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = selective_scan(*args)
        out_ref = selective_scan_ref(*args)
        out_ckpt = selective_scan(*args, chunk=16, checkpoint_chunks=True)
    for o in (out, out_ref, out_ckpt):
        assert o.dtype == torch.float32
        assert torch.allclose(o, ref, atol=1e-4)


def test_mixer_scan_runs_float32_under_autocast():
    torch.manual_seed(0)
    m = MambaMixer(16, d_state=4).eval()
    x = torch.randn(2, 150, 16)
    with torch.no_grad():
        full = m(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = m(x)
    assert torch.allclose(low.float(), full, atol=0.05 * full.abs().max().item())


def test_scan_state_decays_with_negative_a():
    x = torch.zeros(1, 40, 1)
    x[:, 0] = 1.0
    delta = torch.full((1, 40, 1), 0.5)
    A = torch.full((1, 1), -1.0)
    Bm = torch.ones(1, 40, 1)
    C = torch.ones(1, 40, 1)
    y = selective_scan(x, delta, A, Bm, C)[0, :, 0]
    expected = 0.5 * torch.exp(-0.5 * torch.arange(40).float())
    assert torch.allclose(y, expected, atol=1e-6)


def test_mixer_initialisation():
    torch.manual_seed(0)
    m = MambaMixer(64)
    assert m.d_inner == 128 and m.dt_rank == 4 and m.d_state == 16
    assert m.in_proj.bias is None and m.x_proj.bias is None and m.out_proj.bias is None
    assert m.dt_proj.bias is not None
    assert torch.allclose(m.A_log, torch.log(torch.arange(1, 17).float()).repeat(128, 1))
    assert torch.equal(m.D, torch.ones(128))
    dt = torch.nn.functional.softplus(m.dt_proj.bias)
    assert dt.min() >= 1e-3 * 0.999 and dt.max() <= 1e-1 * 1.001
    logs = dt.log()
    assert logs.min() < math.log(2e-3) and logs.max() > math.log(5e-2)
    assert m.dt_proj.weight.abs().max() <= m.dt_rank**-0.5


def test_mixer_matches_manual_reference():
    torch.manual_seed(0)
    m = MambaMixer(16, d_state=4).eval()
    x = torch.randn(2, 70, 16)
    with torch.no_grad():
        xi, z = m.in_proj(x).chunk(2, dim=-1)
        xi = torch.nn.functional.silu(m.conv(xi))
        dt, B, C = m.x_proj(xi).split([m.dt_rank, 4, 4], dim=-1)
        delta = torch.nn.functional.softplus(m.dt_proj(dt))
        y = selective_scan_ref(xi, delta, -torch.exp(m.A_log), B, C) + m.D * xi
        expected = m.out_proj(y * torch.nn.functional.silu(z))
        assert torch.allclose(m(x), expected, atol=1e-4)


def test_block_is_pre_norm_residual():
    torch.manual_seed(0)
    blk = MambaBlock(16, d_state=4).eval()
    x = torch.randn(2, 10, 16)
    with torch.no_grad():
        assert torch.allclose(blk(x), x + blk.mixer(blk.norm(x)), atol=1e-6)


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
    model = Mamba(**TINY)
    b, q, pos, length = make_inputs(2, 12, [12, 8])
    model(b, q, pos, length).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
    assert model.blocks[0].mixer.A_log.grad.abs().sum() > 0
    assert model.blocks[0].mixer.dt_proj.bias.grad.abs().sum() > 0
    assert model.front.emb_len.weight.grad.abs().sum() > 0


def run_loss_and_grads(checkpoint, checkpoint_chunks=False):
    torch.manual_seed(0)
    model = Mamba(**TINY, checkpoint=checkpoint, checkpoint_chunks=checkpoint_chunks).train()
    b, q, pos, length = make_inputs(2, 70, [70, 50])
    logits = model(b, q, pos, length)
    loss = logits.pow(2).mean()
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}


def test_checkpoint_matches_plain():
    loss_a, grads_a = run_loss_and_grads(False)
    loss_b, grads_b = run_loss_and_grads(True)
    assert abs(loss_a - loss_b) < 1e-6
    for n in grads_a:
        assert torch.allclose(grads_a[n], grads_b[n], atol=1e-6), n


def test_chunk_checkpoint_matches_plain():
    loss_a, grads_a = run_loss_and_grads(False)
    loss_b, grads_b = run_loss_and_grads(True, checkpoint_chunks=True)
    assert abs(loss_a - loss_b) < 1e-6
    for n in grads_a:
        assert torch.allclose(grads_a[n], grads_b[n], atol=1e-5), n


def test_flops_linear_in_length():
    model = tiny()
    f1, f2 = model.flops(128), model.flops(256)
    assert isinstance(f1, int)
    assert abs(f2 / f1 - 2.0) < 1e-9


def test_default_size_param_count():
    n = sum(p.numel() for p in Mamba().parameters())
    assert 5.2e6 < n < 5.6e6
