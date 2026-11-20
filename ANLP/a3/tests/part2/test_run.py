import json

import yaml

from src.part2 import run as run_mod
from src.part2 import train as train_mod
from tests.part2.helpers import make_cfg, make_datasets

DIMS = {"profile": 4, "spacy": 5, "bert": 6, "content": 7}


def setup(tmp_path, monkeypatch, **overrides):
    cfg = make_cfg(tmp_path, epochs=2, **overrides)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    calls = []

    def fake_load(c, feature):
        calls.append(feature)
        return make_datasets(dim=DIMS[feature])

    monkeypatch.setattr(train_mod, "load_datasets", fake_load)
    return cfg, path, calls


def args(path, *extra):
    return ["--config", str(path), "--device", "cpu", "--no-wandb", *extra]


def test_main_writes_results_and_summary(tmp_path, monkeypatch):
    cfg, path, calls = setup(tmp_path, monkeypatch)
    run_mod.main(args(path))
    results = json.loads((tmp_path / "output" / "results.json").read_text())
    metrics = {"accuracy", "precision", "recall", "f1"}
    assert list(results) == ["part_a", "part_b"]
    assert list(results["part_a"]) == ["mlp", "gcn", "sage", "gat", "bigcn"]
    assert list(results["part_b"]) == ["profile", "spacy", "bert", "content"]
    for section in results.values():
        for cell in section.values():
            assert set(cell) == metrics
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    cell = summary["comparison"]["gcn"]
    assert cell["n"] == 2 and set(cell["f1"]) == {"mean", "std"}
    assert results["part_a"]["gcn"]["f1"] == cell["f1"]["mean"]
    runs = sorted(p.name for p in (tmp_path / "results" / "runs").glob("*.json"))
    assert len(runs) == 5 * 2 + 3 * 2
    assert "sage_bert_s0.json" in runs
    assert results["part_b"]["bert"] == results["part_a"]["sage"]
    assert calls.count("bert") == 1


def test_ta_writes_separate_outputs(tmp_path, monkeypatch):
    cfg, path, _ = setup(tmp_path, monkeypatch)
    run_mod.main(args(path, "--only", "ablation"))
    original = (tmp_path / "output" / "results.json").read_text()
    run_mod.main(args(path, "--ta"))
    assert (tmp_path / "output" / "results.json").read_text() == original
    ta = json.loads((tmp_path / "output" / "results_ta.json").read_text())
    assert list(ta) == ["part_a", "part_b"]
    assert (tmp_path / "results" / "runs_ta" / "sage_bert_s0.json").exists()
    assert not (tmp_path / "results" / "runs" / "root_mlp_bert_s0.json").exists()


def test_skip_existing_reuses_run_jsons(tmp_path, monkeypatch):
    cfg, path, calls = setup(tmp_path, monkeypatch)
    run_mod.main(args(path, "--only", "comparison"))
    first = (tmp_path / "output" / "results.json").read_text()
    marker = tmp_path / "results" / "runs" / "gcn_bert_s0.json"
    data = json.loads(marker.read_text())
    data["f1"] = 0.123
    marker.write_text(json.dumps(data))
    calls.clear()
    run_mod.main(args(path, "--only", "comparison", "--skip-existing"))
    assert calls == []
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["comparison"]["gcn"]["f1"]["mean"] != json.loads(first)["part_a"]["gcn"]["f1"]
    run_mod.main(args(path, "--only", "comparison"))
    assert calls == ["bert"]


def test_only_flag_limits_sections_and_merges(tmp_path, monkeypatch):
    cfg, path, _ = setup(tmp_path, monkeypatch)
    run_mod.main(args(path, "--only", "comparison"))
    results = json.loads((tmp_path / "output" / "results.json").read_text())
    assert list(results) == ["part_a"]
    run_mod.main(args(path, "--only", "ablation", "--skip-existing"))
    results = json.loads((tmp_path / "output" / "results.json").read_text())
    assert list(results) == ["part_a", "part_b"]


def test_summarize_sample_std():
    runs = [{"accuracy": a, "precision": a, "recall": a, "f1": a} for a in (0.5, 0.7)]
    out = run_mod.summarize(runs)
    assert out["f1"]["mean"] == 0.6
    assert abs(out["f1"]["std"] - 0.14142135623730953) < 1e-9
    assert run_mod.summarize(runs[:1])["f1"]["std"] == 0.0


def test_stale_config_hash_forces_retrain_and_resets_summary(tmp_path, monkeypatch):
    cfg, path, calls = setup(tmp_path, monkeypatch)
    run_mod.main(args(path, "--only", "comparison"))
    run_file = tmp_path / "results" / "runs" / "gcn_bert_s0.json"
    assert json.loads(run_file.read_text())["config_hash"] == run_mod.config_hash(cfg)
    run_mod.main(args(path, "--only", "comparison", "--skip-existing"))
    assert calls == ["bert"]
    cfg["train"]["lr"] = 0.02
    path.write_text(yaml.safe_dump(cfg))
    calls.clear()
    run_mod.main(args(path, "--only", "ablation", "--skip-existing"))
    assert "bert" in calls
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert "comparison" not in summary
    assert summary["config_hash"] == run_mod.config_hash(cfg)
    results = json.loads((tmp_path / "output" / "results.json").read_text())
    assert list(results) == ["part_b"]
    assert not list((tmp_path / "results" / "runs").glob("*.tmp"))
    sage_run = json.loads((tmp_path / "results" / "runs" / "sage_bert_s0.json").read_text())
    assert sage_run["config_hash"] == run_mod.config_hash(cfg)
