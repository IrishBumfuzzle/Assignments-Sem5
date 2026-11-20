import itertools
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from src.part1 import train as train_mod
from src.part1.data import PLAIN, CipherDataset, collate, decode_plain, parse_cipher
from src.part1.metrics import compute_metrics
from src.part1.models import build_model
from src.part1.synthetic import K, make_rows

SENTENCES = [
    "the quick brown fox jumps over the lazy dog",
    "she sells sea shells by the sea shore",
    "a journey of a thousand miles begins with a single step",
    "to be or not to be that is the question",
    "all that glitters is not gold",
    "better late than never but never late is better",
    "the early bird catches the worm",
    "actions speak louder than words",
]

TINY = {
    "transformer": dict(d_model=32, n_layers=2, n_heads=4, mlp_hidden=48),
    "mamba": dict(d_model=32, n_layers=2),
    "deltanet": dict(d_model=32, n_layers=2, n_heads=2, mlp_hidden=48),
    "hybrid": dict(d_model=32, n_stages=1, n_heads=2, mlp_hidden=48),
}


@pytest.fixture(scope="module")
def cfg():
    with open("config/part1/config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["train"].update(
        steps=30, lr=3.0e-3, warmup=3, eval_every=10, eval_rows=8, max_tokens=400, num_workers=0, max_len=128, eval_window=64
    )
    return cfg


@pytest.fixture(scope="module")
def rows():
    base = [{"id": i, "cipher": "", "text": s} for i, s in enumerate(SENTENCES * 5)]
    return make_rows(base[:36], "s0", seed=1), make_rows(base[36:], "s0", seed=2)


@pytest.mark.parametrize("name", list(TINY))
def test_smoke_train(name, cfg, rows, tmp_path):
    train_rows, val_rows = rows
    out = {"checkpoint_dir": tmp_path / "ckpt", "results_dir": tmp_path / "res"}
    result = train_mod.train_one(
        "s0", name, cfg, out, train_rows, val_rows, model_kwargs_override=TINY[name], device="cpu"
    )
    assert result["loss_last"] < result["loss_first"]
    ckpt = torch.load(tmp_path / "ckpt" / f"s0_{name}.pt")
    assert ckpt["model"] == name and ckpt["task"] == "s0"
    assert ckpt["kwargs"]["checkpoint"] is True
    model = build_model(name, **ckpt["kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    saved = json.loads((tmp_path / "res" / f"train_s0_{name}_s42.json").read_text())
    assert saved["params"] == result["params"] > 0
    assert saved["flops_1024"] > 0
    assert 0.0 <= saved["best_metrics"]["char_acc"] <= 1.0
    assert 1 <= saved["best_step"] <= 30


def test_config_model_kwargs_reach_checkpoint(cfg, rows, tmp_path):
    out = {"checkpoint_dir": tmp_path, "results_dir": tmp_path}
    override = TINY["mamba"]
    train_mod.train_one("s0", "mamba", cfg, out, *rows, model_kwargs_override=override, device="cpu")
    kwargs = torch.load(tmp_path / "s0_mamba.pt")["kwargs"]
    assert kwargs["compile_scan"] is True and kwargs["checkpoint_chunks"] is True
    assert kwargs["d_model"] == 32


def long_rows(n_chars=150):
    text = " ".join(SENTENCES)[:n_chars]
    return make_rows([{"id": 0, "cipher": "", "text": text}, {"id": 1, "cipher": "", "text": SENTENCES[0]}], "s0", seed=3)


def manual_windows(model, row, window):
    b_ids, q_ids = parse_cipher(row["cipher"])
    length = len(b_ids)
    step = window or length
    out = []
    for s in range(0, length, step):
        e = min(s + step, length)
        logits = model(
            torch.tensor([b_ids[s:e]]),
            torch.tensor([q_ids[s:e]]),
            torch.arange(s, e).unsqueeze(0),
            torch.tensor([length]),
        )
        out.append(decode_plain(logits.argmax(-1)[0].tolist()))
    return "".join(out)


@pytest.mark.parametrize("name", list(TINY))
@pytest.mark.parametrize("window", [64, 0])
def test_predict_rows_windows_match_manual(name, window):
    rows = long_rows()
    torch.manual_seed(0)
    model = build_model(name, **TINY[name]).eval()
    preds = train_mod.predict_rows(model, rows, torch.device("cpu"), max_tokens=300, window=window)
    with torch.no_grad():
        expected = [manual_windows(model, r, window) for r in rows]
    assert preds == expected
    assert [len(p) for p in preds] == [len(r["text"]) for r in rows]
    assert all(set(p) <= set(PLAIN) for p in preds)


def test_rows_within_window_are_unaffected_by_windowing():
    rows = long_rows()
    torch.manual_seed(0)
    model = build_model("transformer", **TINY["transformer"]).eval()
    cpu = torch.device("cpu")
    windowed = train_mod.predict_rows(model, rows, cpu, 300, 64)
    full = train_mod.predict_rows(model, rows, cpu, 300, 0)
    assert windowed[1] == full[1]
    assert len(windowed[0]) == len(full[0]) == 150


def test_evaluate_reports_short_and_long():
    rows = long_rows()
    torch.manual_seed(0)
    model = build_model("deltanet", **TINY["deltanet"]).eval()
    cpu = torch.device("cpu")
    m = train_mod.evaluate(model, rows, 300, cpu, 64, 64, 60)
    assert 0.0 <= m["char_acc_short"] <= 1.0 and 0.0 <= m["char_acc_long"] <= 1.0
    m = train_mod.evaluate(model, rows, 300, cpu, 64, 64, 1024)
    assert m["char_acc_long"] is None
    assert m["char_acc_short"] == pytest.approx(m["char_acc"])


@pytest.mark.parametrize("name", list(TINY))
def test_micro_batch_gradients_match_full_batch(name, rows):
    train_rows, _ = rows
    items = [CipherDataset(train_rows, 128, "head")[i] for i in range(5)]
    batch = train_mod.collate_padded(items)
    cpu = torch.device("cpu")
    grads = []
    for micro in (2, 64):
        torch.manual_seed(0)
        model = build_model(name, **TINY[name])
        loss = train_mod.accumulate_grads(model, batch, micro, cpu)
        grads.append((loss, [p.grad.clone() for p in model.parameters()]))
    assert grads[0][0] == pytest.approx(grads[1][0], rel=1e-5)
    for g0, g1 in zip(grads[0][1], grads[1][1]):
        assert torch.allclose(g0, g1, atol=1e-5, rtol=1e-4)
    torch.manual_seed(0)
    model = build_model(name, **TINY[name])
    logits = model(*(batch[k] for k in ("b", "q", "pos", "length")))
    ref = F.cross_entropy(logits.reshape(-1, 27), batch["y"].reshape(-1), ignore_index=-100)
    assert grads[1][0] == pytest.approx(ref.item(), rel=1e-5)


@pytest.mark.parametrize("name", list(TINY))
def test_padding_does_not_change_real_logits(name, rows):
    train_rows, _ = rows
    items = [CipherDataset(train_rows, 128, "head")[i] for i in range(4)]
    plain, padded = collate(items), train_mod.collate_padded(items)
    assert padded["b"].shape[1] % 64 == 0 and padded["b"].shape[1] >= plain["b"].shape[1]
    torch.manual_seed(0)
    model = build_model(name, **TINY[name]).eval()
    with torch.no_grad():
        a = model(*(plain[k] for k in ("b", "q", "pos", "length")))
        b = model(*(padded[k] for k in ("b", "q", "pos", "length")))
    for i, n in enumerate(plain["n"].tolist()):
        assert torch.allclose(a[i, :n], b[i, :n], atol=1e-5, rtol=1e-4)


def test_batch_composition_changes_across_epochs(cfg):
    base = [{"id": i, "cipher": "", "text": "a" * (i + 1)} for i in range(40)]
    data = make_rows(base, "s0", seed=1)
    tcfg = {**cfg["train"], "max_tokens": 640, "num_workers": 0}
    stream = train_mod.batch_stream(data, "head", tcfg, seed=0)
    epochs = []
    for _ in range(2):
        epochs.append({frozenset(b["length"].tolist()) for b in itertools.islice(stream, 4)})
    assert epochs[0] != epochs[1]
    assert all(len(g) == 10 for e in epochs for g in e)


def test_lr_schedule():
    f = train_mod.lr_factor
    assert f(0, 10, 100) == pytest.approx(0.1)
    assert f(9, 10, 100) == pytest.approx(1.0)
    assert f(10, 10, 100) == pytest.approx(1.0)
    assert f(100, 10, 100) == pytest.approx(0.1)
    assert f(55, 10, 100) == pytest.approx(0.55, abs=1e-6)


def test_no_weight_decay_on_norms_biases_embeddings(cfg):
    torch.manual_seed(0)
    model = build_model("mamba", **TINY["mamba"])
    opt = train_mod.build_optimizer(model, cfg["train"])
    decayed = {id(p) for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]}
    for name, p in model.named_parameters():
        if p.ndim < 2 or "emb" in name or "norm" in name or name.endswith("A_log"):
            assert id(p) not in decayed, name
        elif "proj" in name and name.endswith("weight"):
            assert id(p) in decayed, name


def synthetic_rows(task):
    base = [{"id": i, "cipher": "", "text": t} for i, t in enumerate(SENTENCES)]
    return make_rows(base, task, seed=3)


@pytest.mark.parametrize("task", ["s0", "s1"])
def test_evaluate_adds_post_crib_metrics_for_synthetic_tasks(task):
    rows = synthetic_rows(task)
    torch.manual_seed(0)
    model = build_model("transformer", **TINY["transformer"]).eval()
    cpu = torch.device("cpu")
    m = train_mod.evaluate(model, rows, 400, cpu, 64, 64, 1024, task)
    preds = train_mod.predict_rows(model, rows, cpu, 400, 64)
    golds = [r["text"] for r in rows]
    assert m["char_acc"] == pytest.approx(compute_metrics(preds, golds)["char_acc"])
    post = compute_metrics([p[K:] for p in preds], [g[K:] for g in golds])["char_acc"]
    assert m["char_acc_postcrib"] == pytest.approx(post)
    by_distance = m["acc_by_distance"]
    assert list(by_distance) == ["0-8", "8-16", "16-32", "32-64", "64-128", "128-256", "256-512", "512-1024"]
    assert sum(b["count"] for b in by_distance.values()) == sum(len(g) - K for g in golds)
    json.dumps(m)


def test_evaluate_omits_post_crib_metrics_for_real_task():
    rows = synthetic_rows("s0")
    torch.manual_seed(0)
    model = build_model("transformer", **TINY["transformer"]).eval()
    m = train_mod.evaluate(model, rows, 400, torch.device("cpu"), 64, 64, 1024, "real")
    assert "acc_by_distance" not in m and "char_acc_postcrib" not in m


def test_flatten_metrics_expands_distance_bins_and_drops_none():
    flat = train_mod.flatten_metrics(
        {"char_acc": 0.5, "char_acc_long": None, "acc_by_distance": {"0-8": {"hits": 1, "count": 2, "acc": 0.5}, "8-16": {"hits": 0, "count": 0, "acc": None}}}
    )
    assert flat == {"char_acc": 0.5, "acc_by_distance/0-8": 0.5}


def test_train_one_logs_post_crib_metrics_and_real_tokens(cfg, tmp_path):
    out = {"checkpoint_dir": tmp_path, "results_dir": tmp_path}
    train_rows, val_rows = synthetic_rows("s1") * 4, synthetic_rows("s1")
    result = train_mod.train_one("s1", "transformer", cfg, out, train_rows, val_rows, TINY["transformer"], device="cpu", steps=4)
    saved = json.loads((tmp_path / "train_s1_transformer_s42.json").read_text())
    assert "acc_by_distance" in saved["best_metrics"] and "char_acc_postcrib" in saved["best_metrics"]
    assert saved["steps"] == 4 and saved["real_tokens_total"] > 0
    assert saved["real_tokens_per_step"] == pytest.approx(saved["real_tokens_total"] / 4)
    assert saved["bf16"] is False and saved["seed"] == 42
    assert result["real_tokens_total"] == saved["real_tokens_total"]


def test_seed_overrides_init_and_names_outputs(cfg, rows, tmp_path, monkeypatch):
    pushed = []
    monkeypatch.setattr(train_mod, "push_checkpoint", lambda *a: pushed.append(a))
    out = {"checkpoint_dir": tmp_path / "ckpt", "results_dir": tmp_path / "res"}
    run = lambda **kw: train_mod.train_one("s0", "transformer", cfg, out, *rows, TINY["transformer"], device="cpu", push=True, steps=3, **kw)
    default, again, other = run(), run(seed=cfg["seed"]), run(seed=7)
    assert default["loss_first"] == again["loss_first"] and default["loss_first"] != other["loss_first"]
    assert other["seed"] == 7 and default["seed"] == cfg["seed"]
    assert (tmp_path / "ckpt" / "s0_transformer.pt").exists()
    assert (tmp_path / "ckpt" / "s0_transformer_s7.pt").exists()
    assert (tmp_path / "res" / "train_s0_transformer_s42.json").exists()
    assert (tmp_path / "res" / "train_s0_transformer_s7.json").exists()
    assert [Path(a[0]).name for a in pushed] == ["s0_transformer.pt"] * 2


def test_resolve_steps():
    tcfg = {"steps": 10, "steps_by_task": {"s0": 2, "real": 5}}
    assert train_mod.resolve_steps(tcfg, "s0") == 2
    assert train_mod.resolve_steps(tcfg, "s1") == 10
    assert train_mod.resolve_steps(tcfg, "real", override=3) == 3
    assert train_mod.resolve_steps({"steps": 10}, "s0") == 10


def test_batch_stream_is_one_loader_and_deterministic(cfg):
    base = [{"id": i, "cipher": "", "text": "a" * (i + 1)} for i in range(40)]
    data = make_rows(base, "s0", seed=1)
    tcfg = {**cfg["train"], "max_tokens": 640, "num_workers": 0}
    first = [b["length"].tolist() for b in itertools.islice(train_mod.batch_stream(data, "head", tcfg, seed=5), 9)]
    second = [b["length"].tolist() for b in itertools.islice(train_mod.batch_stream(data, "head", tcfg, seed=5), 9)]
    other = [b["length"].tolist() for b in itertools.islice(train_mod.batch_stream(data, "head", tcfg, seed=6), 9)]
    assert first == second and first != other


def write_real_data(root, n_train=12, n_val=6):
    base = [{"id": f"x:{i}", "cipher": "", "text": SENTENCES[i % len(SENTENCES)]} for i in range(n_train + n_val)]
    for split, chunk in (("train", base[:n_train]), ("validation", base[n_train:])):
        (root / split).mkdir(parents=True)
        rows = make_rows(chunk, "s0", seed=9)
        with open(root / split / "cipher.jsonl", "w") as fc, open(root / split / "cleaned.jsonl", "w") as ft:
            for r in rows:
                fc.write(json.dumps({"id": r["id"], "ciphertext": r["cipher"]}) + "\n")
                ft.write(json.dumps({"id": r["id"], "text": r["text"]}) + "\n")


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "load_dotenv", lambda: None)
    monkeypatch.delenv("WANDB_KEY", raising=False)
    write_real_data(tmp_path / "data")
    with open("config/part1/config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(
        data_root=str(tmp_path / "data"),
        results_dir=str(tmp_path / "res"),
        checkpoint_dir=str(tmp_path / "ckpt"),
        model_kwargs=TINY,
        tasks=["s0", "real"],
    )
    cfg["train"].update(
        steps=4, steps_by_task={"s0": 3, "real": 2}, warmup=1, eval_every=100, eval_rows=6, max_tokens=400, num_workers=0, max_len=64, eval_window=64, micro_rows=4
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return tmp_path, path


def run_cli(path, *extra):
    train_mod.main(["--config", str(path), "--no-wandb", "--device", "cpu", "--model", "transformer", *extra])


def test_cli_uses_steps_by_task_and_steps_override(cli):
    tmp, path = cli
    run_cli(path)
    steps = {t: json.loads((tmp / "res" / f"train_{t}_transformer_s42.json").read_text())["steps"] for t in ("s0", "real")}
    assert steps == {"s0": 3, "real": 2}
    run_cli(path, "--steps", "1", "--seed", "5")
    assert json.loads((tmp / "res" / "train_s0_transformer_s5.json").read_text())["steps"] == 1
    assert (tmp / "ckpt" / "s0_transformer_s5.pt").exists() and (tmp / "ckpt" / "s0_transformer.pt").exists()


def test_cli_skip_existing(cli, capsys):
    tmp, path = cli
    run_cli(path, "--task", "s0")
    result = tmp / "res" / "train_s0_transformer_s42.json"
    before = result.stat().st_mtime_ns
    capsys.readouterr()
    run_cli(path, "--task", "s0", "--skip-existing")
    out = capsys.readouterr().out
    assert result.stat().st_mtime_ns == before
    assert out.count("skip s0/transformer seed 42") == 1 and "step" not in out
    run_cli(path, "--task", "s0", "--skip-existing", "--seed", "8")
    assert (tmp / "res" / "train_s0_transformer_s8.json").exists()


def test_cli_rejects_unknown_model_and_task(cli):
    _, path = cli
    for flag, value in (("--model", "lstm"), ("--task", "s2")):
        with pytest.raises(SystemExit):
            train_mod.parse_args([flag, value])
