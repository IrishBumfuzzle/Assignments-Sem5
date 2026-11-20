import torch

from src.part2 import train as train_mod
from tests.part2.helpers import make_cfg, make_datasets


def test_run_one_learns_root_signal(tmp_path):
    cfg = make_cfg(tmp_path)
    for name in ("root_mlp", "sage", "bigcn"):
        result = train_mod.run_one(name, "synthetic", 0, cfg, "cpu", make_datasets())
        assert result["f1"] > 0.8
        assert set(result) == {"accuracy", "precision", "recall", "f1", "best_epoch", "val_f1", "params"}
        assert result["params"] > 0


def test_run_one_deterministic_per_seed(tmp_path):
    cfg = make_cfg(tmp_path, epochs=4)
    ds = make_datasets()
    a = train_mod.run_one("gat", "synthetic", 3, cfg, "cpu", ds)
    b = train_mod.run_one("gat", "synthetic", 3, cfg, "cpu", ds)
    c = train_mod.run_one("gat", "synthetic", 4, cfg, "cpu", ds)
    assert a == b
    assert a != c


def test_best_epoch_selected_by_val_f1_with_ties_to_earlier(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path, epochs=5)
    ds = make_datasets()
    val_f1 = iter([0.4, 0.9, 0.9, 0.6, 0.2])
    snapshots = []
    seen = {}

    def fake_evaluate(model, loader, device):
        state = {k: v.clone() for k, v in model.state_dict().items()}
        if loader.dataset is ds["val"]:
            snapshots.append(state)
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": next(val_f1)}
        seen["state"] = state
        return {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}

    monkeypatch.setattr(train_mod, "evaluate", fake_evaluate)
    result = train_mod.run_one("root_mlp", "synthetic", 0, cfg, "cpu", ds)
    assert result["best_epoch"] == 2
    assert result["val_f1"] == 0.9
    assert all(torch.equal(seen["state"][k], snapshots[1][k]) for k in seen["state"])
    assert not all(torch.equal(seen["state"][k], snapshots[4][k]) for k in seen["state"])


def test_metrics_binary_positive_class_one():
    m = train_mod.compute_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert m["accuracy"] == 0.75
    assert m["precision"] == 1.0
    assert m["recall"] == 0.5
    assert abs(m["f1"] - 2 / 3) < 1e-9
    zero = train_mod.compute_metrics([1, 1], [0, 0])
    assert zero["precision"] == 0.0 and zero["f1"] == 0.0


def test_start_wandb_skips_without_key(monkeypatch):
    monkeypatch.delenv("WANDB_KEY", raising=False)
    assert train_mod.start_wandb("p", "n", {}) is None


def test_seed_everything_enables_deterministic_algorithms():
    torch.use_deterministic_algorithms(False)
    train_mod.seed_everything(0)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.benchmark is False
