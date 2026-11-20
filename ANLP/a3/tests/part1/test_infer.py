import json
import shutil

import pytest
import torch
import yaml

from src.part1 import bench, infer
from src.part1 import train as train_mod
from src.part1.models import build_model
from src.part1.synthetic import make_rows

SENTENCES = [
    "the quick brown fox jumps over the lazy dog",
    "she sells sea shells by the sea shore",
    "a journey of a thousand miles begins with a single step",
    "to be or not to be that is the question",
    "all that glitters is not gold",
]

TINY = {
    "transformer": dict(d_model=32, n_layers=2, n_heads=4, mlp_hidden=48),
    "mamba": dict(d_model=32, n_layers=2, checkpoint_chunks=True, compile_scan=True),
    "deltanet": dict(d_model=32, n_layers=2, n_heads=2, mlp_hidden=48),
    "hybrid": dict(d_model=32, n_stages=1, n_heads=2, mlp_hidden=48, checkpoint_chunks=True, compile_scan=True),
}

WINDOW = 64


def make_split(seed, long_row=False):
    texts = list(SENTENCES)
    if long_row:
        texts[2] = " ".join(SENTENCES)
    base = [{"id": f"split:{i:09d}", "cipher": "", "text": t} for i, t in enumerate(texts)]
    return make_rows(base, "s0", seed)


def write_split(root, rows, with_cleaned=True):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "cipher.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "ciphertext": r["cipher"]}) + "\n")
    if with_cleaned:
        with open(root / "cleaned.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "text": r["text"]}) + "\n")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_NUMBER", "2024999")
    monkeypatch.setattr(infer, "load_dotenv", lambda: None)
    with open("config/part1/config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(
        data_root=str(tmp_path / "data"),
        heldout_dir=str(tmp_path / "data" / "heldout"),
        output_dir=str(tmp_path / "output"),
        results_dir=str(tmp_path / "results"),
        checkpoint_dir=str(tmp_path / "models"),
        model_kwargs=TINY,
        roll_number="",
    )
    cfg["train"].update(eval_window=WINDOW, max_tokens=400, micro_rows=2)
    splits = {"validation": make_split(1, long_row=True), "test": make_split(2)}
    for name, rows in splits.items():
        write_split(tmp_path / "data" / name, rows)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    (tmp_path / "models").mkdir()
    for name, kwargs in TINY.items():
        torch.manual_seed(0)
        model = build_model(name, **kwargs)
        torch.save(
            {"model": name, "task": "real", "kwargs": {**kwargs, "checkpoint": True}, "state_dict": model.state_dict()},
            tmp_path / "models" / f"real_{name}.pt",
        )
    return tmp_path, cfg_path, splits


def check_output(path, rows):
    lines = read_lines(path)
    assert [l["id"] for l in lines] == [r["id"] for r in rows]
    assert [len(l["text"]) for l in lines] == [len(r["text"]) for r in rows]
    return lines


@pytest.mark.parametrize("name", list(TINY))
def test_default_run_writes_outputs_and_metrics(name, env):
    tmp, cfg_path, splits = env
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", name])
    for split, rows in splits.items():
        check_output(tmp / "output" / f"{split}_decrypt.jsonl", rows)
        metrics = json.loads((tmp / "results" / f"eval_real_{name}_{split}.json").read_text())
        assert metrics["rows"] == len(rows) and metrics["model"] == name
        assert 0.0 <= metrics["char_acc"] <= 1.0


def test_default_model_is_best_model(env):
    tmp, cfg_path, _ = env
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu"])
    assert (tmp / "results" / "eval_real_hybrid_validation.json").exists()


def test_predictions_match_predict_rows(env):
    tmp, cfg_path, splits = env
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "deltanet"])
    model = infer.load_model(tmp / "models" / "real_deltanet.pt", torch.device("cpu"))
    rows = splits["validation"]
    expected = infer.predict_rows(model, rows, torch.device("cpu"), 400, WINDOW, 2)
    lines = read_lines(tmp / "output" / "validation_decrypt.jsonl")
    assert [l["text"] for l in lines] == expected


def test_heldout_without_cleaned_on_long_row(env):
    tmp, cfg_path, _ = env
    rows = make_split(3, long_row=True)
    assert max(len(r["text"]) for r in rows) > WINDOW
    write_split(tmp / "data" / "heldout", rows, with_cleaned=False)
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "mamba", "--heldout"])
    check_output(tmp / "output" / "heldout_result_2024999.jsonl", rows)
    assert not list((tmp / "results").glob("*heldout*"))
    assert not (tmp / "output" / "validation_decrypt.jsonl").exists()


def test_heldout_with_cleaned_writes_metrics(env):
    tmp, cfg_path, _ = env
    rows = make_split(4)
    write_split(tmp / "data" / "heldout", rows)
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "transformer", "--heldout"])
    check_output(tmp / "output" / "heldout_result_2024999.jsonl", rows)
    metrics = json.loads((tmp / "results" / "eval_real_transformer_heldout.json").read_text())
    assert metrics["rows"] == len(rows)


def test_heldout_requires_roll_number(env, monkeypatch):
    tmp, cfg_path, _ = env
    monkeypatch.delenv("ROLL_NUMBER")
    write_split(tmp / "data" / "heldout", make_split(3), with_cleaned=False)
    with pytest.raises(SystemExit, match="ROLL_NUMBER"):
        infer.main(["--config", str(cfg_path), "--local", "--heldout"])
    assert not (tmp / "output").exists()


def test_checkpoint_path_local_and_hub(env, monkeypatch):
    tmp, cfg_path, _ = env
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg.update(from_hub=True, hub_repo="user/repo")
    assert infer.checkpoint_path(cfg, "real", "mamba", local=True) == tmp / "models" / "real_mamba.pt"
    calls = []
    monkeypatch.setattr(infer, "hf_hub_download", lambda **kw: calls.append(kw) or "fetched.pt")
    monkeypatch.setenv("HUGGINGFACE_KEY", "secret")
    assert infer.checkpoint_path(cfg, "s1", "hybrid", local=False) == "fetched.pt"
    assert calls == [{"repo_id": "user/repo", "filename": "s1/hybrid.pt", "token": "secret"}]
    monkeypatch.delenv("HUGGINGFACE_KEY")
    infer.checkpoint_path(cfg, "real", "hybrid", local=False)
    assert calls[-1]["token"] is None


def test_checkpoint_path_requires_hub_repo(env):
    tmp, cfg_path, _ = env
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg.update(from_hub=True, hub_repo="")
    with pytest.raises(SystemExit, match="hub_repo is empty"):
        infer.checkpoint_path(cfg, "real", "mamba", local=False)
    assert infer.checkpoint_path(cfg, "real", "mamba", local=True) == tmp / "models" / "real_mamba.pt"


def test_roll_number_falls_back_to_config(env, monkeypatch):
    tmp, cfg_path, _ = env
    monkeypatch.delenv("ROLL_NUMBER")
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["roll_number"] = "2020111"
    cfg_path.write_text(yaml.safe_dump(cfg))
    rows = make_split(3)
    write_split(tmp / "data" / "heldout", rows, with_cleaned=False)
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "mamba", "--heldout"])
    check_output(tmp / "output" / "heldout_result_2020111.jsonl", rows)


def test_env_roll_number_wins_over_config(env):
    tmp, cfg_path, _ = env
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["roll_number"] = "2020111"
    cfg_path.write_text(yaml.safe_dump(cfg))
    write_split(tmp / "data" / "heldout", make_split(3), with_cleaned=False)
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "mamba", "--heldout"])
    assert (tmp / "output" / "heldout_result_2024999.jsonl").exists()


def test_heldout_dir_override(env):
    tmp, cfg_path, _ = env
    rows = make_split(5)
    write_split(tmp / "elsewhere", rows, with_cleaned=False)
    infer.main(
        ["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "mamba", "--heldout", "--heldout-dir", str(tmp / "elsewhere")]
    )
    check_output(tmp / "output" / "heldout_result_2024999.jsonl", rows)


def test_missing_heldout_names_path_and_config_key(env):
    tmp, cfg_path, _ = env
    with pytest.raises(SystemExit, match=r"heldout.*cipher\.jsonl.*heldout_dir"):
        infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--heldout"])
    assert not (tmp / "output").exists()


def test_invalid_task_and_model_rejected():
    for flag, value in (("--task", "s2"), ("--model", "lstm")):
        with pytest.raises(SystemExit):
            infer.parse_args([flag, value])


@pytest.mark.parametrize("task", ["s0", "s1"])
def test_synthetic_task_scores_synthetic_rows(task, env):
    tmp, cfg_path, _ = env
    shutil.copy(tmp / "models" / "real_transformer.pt", tmp / "models" / f"{task}_transformer.pt")
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "transformer", "--task", task])
    seed = yaml.safe_load(cfg_path.read_text())["seed"]
    model = infer.load_model(tmp / "models" / f"{task}_transformer.pt", torch.device("cpu"))
    for split, offset in (("validation", 1), ("test", 2)):
        cleaned = read_lines(tmp / "data" / split / "cleaned.jsonl")
        expected = make_rows([{"id": r["id"], "cipher": "", "text": r["text"]} for r in cleaned], task, seed + offset)
        lines = check_output(tmp / "output" / f"{task}_{split}_decrypt.jsonl", expected)
        assert [l["text"] for l in lines] == infer.predict_rows(model, expected, torch.device("cpu"), 400, WINDOW, 2)
        metrics = json.loads((tmp / "results" / f"eval_{task}_transformer_{split}.json").read_text())
        assert metrics["task"] == task and metrics["rows"] == len(expected)
        assert "char_acc_postcrib" in metrics and "acc_by_distance" in metrics
        assert metrics["acc_by_distance"]["0-8"]["count"] > 0
    assert not (tmp / "output" / "validation_decrypt.jsonl").exists()
    assert not (tmp / "output" / "test_decrypt.jsonl").exists()


def test_synthetic_validation_matches_training_validation(env):
    tmp, cfg_path, _ = env
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["train"].update(eval_rows=3, max_train_rows=3)
    shutil.copytree(tmp / "data" / "validation", tmp / "data" / "train")
    real_train, real_val = train_mod.load_real_rows(cfg)
    assert len(real_val) == 3
    expected = train_mod.task_rows("s1", real_train, real_val, cfg["seed"])[1]
    assert infer.split_rows(cfg, "s1", "validation") == expected


def test_heldout_rejected_for_synthetic_task(env):
    tmp, cfg_path, _ = env
    write_split(tmp / "data" / "heldout", make_split(3), with_cleaned=False)
    with pytest.raises(SystemExit, match="synthetic"):
        infer.main(["--config", str(cfg_path), "--local", "--heldout", "--task", "s1"])
    assert not (tmp / "output").exists()


def test_eval_json_records_bf16(env):
    tmp, cfg_path, _ = env
    infer.main(["--config", str(cfg_path), "--local", "--device", "cpu", "--model", "mamba"])
    assert json.loads((tmp / "results" / "eval_real_mamba_validation.json").read_text())["bf16"] is False


@pytest.mark.parametrize("name", ["mamba", "hybrid"])
def test_load_model_disables_checkpointing_and_compile(name, env):
    tmp, _, _ = env
    model = infer.load_model(tmp / "models" / f"real_{name}.pt", torch.device("cpu"))
    assert not model.training and model.checkpoint is False
    assert all(not m.compile_scan for m in model.modules() if hasattr(m, "compile_scan"))


def test_bench_writes_scaling_json(env):
    tmp, cfg_path, _ = env
    bench.main(["--config", str(cfg_path), "--lengths", "32", "64", "--device", "cpu"])
    data = json.loads((tmp / "results" / "scaling.json").read_text())
    assert data["lengths"] == [32, 64] and data["device"] == "cpu"
    assert data["bf16"] is False and data["peak_vram_includes_weights"] is True
    assert list(data["models"]) == list(TINY)
    for name, entry in data["models"].items():
        assert entry["params"] > 0
        assert entry["kwargs"]["checkpoint"] is False
        assert [r["length"] for r in entry["results"]] == [32, 64]
        for r in entry["results"]:
            assert r["seconds"] > 0 and r["tokens_per_sec"] == pytest.approx(r["length"] / r["seconds"])
            assert r["peak_vram_mb"] is None and r["error"] is None
            assert r["flops"] > 0 and r["flops_per_token"] == pytest.approx(r["flops"] / r["length"])
    assert data["models"]["mamba"]["kwargs"]["compile_scan"] is False
