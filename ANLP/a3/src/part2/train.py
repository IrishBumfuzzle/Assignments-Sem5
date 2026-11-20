import os
import random
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch_geometric.datasets import UPFD
from torch_geometric.loader import DataLoader

from src.part1.train import start_wandb
from src.part2.models import build_model, count_params

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("once", message=".*does not have a deterministic implementation.*")

SPLITS = ("train", "val", "test")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_datasets(cfg, feature):
    return {s: UPFD(root=cfg["data_root"], name=cfg["dataset"], feature=feature, split=s) for s in SPLITS}


def compute_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p), "recall": float(r), "f1": float(f)}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, golds = [], []
    for batch in loader:
        batch = batch.to(device)
        preds.append(model(batch).argmax(-1).cpu())
        golds.append(batch.y.cpu())
    return compute_metrics(torch.cat(golds).numpy(), torch.cat(preds).numpy())


def run_one(model_name, feature, seed, cfg, device, datasets=None, exp="run", use_wandb=False):
    t = cfg["train"]
    device = torch.device(device)
    seed_everything(seed)
    datasets = datasets or load_datasets(cfg, feature)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(datasets["train"], batch_size=t["batch_size"], shuffle=True, generator=generator)
    val_loader = DataLoader(datasets["val"], batch_size=t["batch_size"])
    test_loader = DataLoader(datasets["test"], batch_size=t["batch_size"])
    in_dim = datasets["train"][0].x.size(-1)
    model = build_model(model_name, in_dim, cfg).to(device)
    params = count_params(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    wandb_config = {"model": model_name, "feature": feature, "seed": seed, "params": params, **t}
    run = start_wandb(cfg["wandb_project"], f"{exp}_{model_name}_{feature}_s{seed}", wandb_config) if use_wandb else None
    best = {"f1": -1.0, "epoch": 0, "state": None}
    try:
        for epoch in range(1, t["epochs"] + 1):
            model.train()
            total, seen = 0.0, 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                loss = F.cross_entropy(model(batch), batch.y)
                loss.backward()
                optimizer.step()
                total += loss.item() * batch.num_graphs
                seen += batch.num_graphs
            val = evaluate(model, val_loader, device)
            if val["f1"] > best["f1"]:
                best = {"f1": val["f1"], "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            if run is not None:
                run.log({"epoch": epoch, "train_loss": total / seen, **{f"val_{k}": v for k, v in val.items()}})
        model.load_state_dict(best["state"])
        test = evaluate(model, test_loader, device)
        if run is not None:
            run.summary.update({f"test_{k}": v for k, v in test.items()} | {"best_epoch": best["epoch"]})
    finally:
        if run is not None:
            run.finish()
    return {**test, "best_epoch": best["epoch"], "val_f1": best["f1"], "params": params}
