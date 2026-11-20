import pytest
import torch

from src.part1.models import MODELS, build_model, count_params
from src.part1.models.deltanet import DeltaNetBlock
from src.part1.models.hybrid import Hybrid
from src.part1.models.mamba import MambaBlock
from tests.part1.test_common import make_inputs

SMALL = {
    "transformer": dict(d_model=32, n_layers=2, n_heads=4, mlp_hidden=48),
    "mamba": dict(d_model=32, n_layers=3),
    "deltanet": dict(d_model=32, n_layers=2, n_heads=2, mlp_hidden=48),
    "hybrid": dict(d_model=32, n_stages=2, n_heads=2, mlp_hidden=48),
}


def small(name, seed=0, **extra):
    torch.manual_seed(seed)
    return build_model(name, **SMALL[name], **extra).eval()


@pytest.fixture(scope="module")
def default_counts():
    return {name: count_params(build_model(name)) for name in MODELS}


def test_factory_registry():
    assert set(MODELS) == {"transformer", "mamba", "deltanet", "hybrid"}
    with pytest.raises(ValueError, match="mamba"):
        build_model("lstm")


@pytest.mark.parametrize("name", list(MODELS))
def test_factory_passes_kwargs(name):
    model = small(name)
    assert isinstance(model, MODELS[name])
    assert model.front.emb_len.weight.shape[1] == 32


def test_parameter_parity(default_counts):
    counts = list(default_counts.values())
    assert all(4.5e6 <= n <= 5.7e6 for n in counts), default_counts
    for n in counts:
        assert all(abs(n - m) / m <= 0.10 for m in counts), default_counts


def test_hybrid_structure():
    model = Hybrid()
    kinds = [type(blk) for blk in model.blocks]
    assert kinds == [MambaBlock, MambaBlock, DeltaNetBlock] * 3
    assert model.blocks[2].mlp.hidden == 768
    assert model.blocks[0].mixer.d_inner == 512


def test_hybrid_forwards_mamba_kwargs():
    model = Hybrid(d_model=32, n_stages=1, d_state=8, checkpoint_chunks=True, compile_scan=True)
    mixer = model.blocks[0].mixer
    assert mixer.d_state == 8
    assert mixer.checkpoint_chunks and mixer.compile_scan


@pytest.mark.parametrize("name", list(MODELS))
def test_output_shape(name):
    model = small(name)
    b, q, pos, length = make_inputs(3, 20, [20, 14, 7])
    assert model(b, q, pos, length).shape == (3, 20, 27)


@pytest.mark.parametrize("name", list(MODELS))
def test_causality(name):
    model = small(name)
    b, q, pos, length = make_inputs(2, 24, [24, 24])
    with torch.no_grad():
        base = model(b, q, pos, length)
        for t in (0, 9, 23):
            b2, q2 = b.clone(), q.clone()
            b2[:, t] = (b2[:, t] + 7) % 63
            q2[:, t] = (q2[:, t] + 3) % 19
            out = model(b2, q2, pos, length)
            assert torch.allclose(out[:, :t], base[:, :t], atol=1e-5)
            assert not torch.allclose(out[:, t:], base[:, t:], atol=1e-5)


@pytest.mark.parametrize("name", list(MODELS))
def test_gradient_reaches_every_parameter(name):
    model = small(name).train()
    b, q, pos, length = make_inputs(2, 16, [16, 10])
    model(b, q, pos, length).sum().backward()
    for pname, p in model.named_parameters():
        assert p.grad is not None, pname


def hybrid_loss_and_grads(checkpoint, **extra):
    model = small("hybrid", checkpoint=checkpoint, **extra).train()
    b, q, pos, length = make_inputs(2, 70, [70, 50])
    loss = model(b, q, pos, length).pow(2).mean()
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}


def test_hybrid_checkpoint_matches_plain():
    loss_a, grads_a = hybrid_loss_and_grads(False)
    loss_b, grads_b = hybrid_loss_and_grads(True, checkpoint_chunks=True)
    assert abs(loss_a - loss_b) < 1e-6
    for n in grads_a:
        assert torch.allclose(grads_a[n], grads_b[n], atol=1e-5), n


@pytest.mark.parametrize("name", ["mamba", "deltanet", "hybrid"])
def test_flops_linear(name):
    model = small(name)
    f1, f2 = model.flops(512), model.flops(1024)
    assert abs(f2 / f1 - 2.0) < 0.05


def test_flops_transformer_superlinear():
    model = small("transformer")
    assert model.flops(2048) / model.flops(1024) > 2.05
