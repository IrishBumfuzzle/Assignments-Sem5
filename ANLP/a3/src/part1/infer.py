import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from src.part1.data import read_jsonl_pairs
from src.part1.models import MODELS, build_model
from src.part1.synthetic import make_rows
from src.part1.train import SYNTHETIC_TASKS, bf16_enabled, predict_rows, task_metrics

SPLIT_SEED_OFFSET = {"validation": 1, "test": 2}


def checkpoint_path(cfg, task, model_name, local):
    if cfg["from_hub"] and not local:
        if not cfg.get("hub_repo"):
            raise SystemExit("from_hub is true but hub_repo is empty in config/part1/config.yaml; set it or pass --local")
        return hf_hub_download(
            repo_id=cfg["hub_repo"],
            filename=f"{task}/{model_name}.pt",
            token=os.environ.get("HUGGINGFACE_KEY") or None,
        )
    return Path(cfg["checkpoint_dir"]) / f"{task}_{model_name}.pt"


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu")
    kwargs = {**ckpt["kwargs"], "checkpoint": False}
    if "compile_scan" in kwargs:
        kwargs["compile_scan"] = False
    model = build_model(ckpt["model"], **kwargs)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def write_predictions(path, rows, preds):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row, text in zip(rows, preds):
            f.write(json.dumps({"id": row["id"], "text": text}) + "\n")


def write_metrics(path, task, model_name, split, preds, rows, short_limit, bf16):
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = task_metrics(preds, [r["text"] for r in rows], task, short_limit)
    with open(path, "w") as f:
        json.dump({"task": task, "model": model_name, "split": split, "rows": len(rows), "bf16": bf16, **metrics}, f, indent=2)


def split_rows(cfg, task, split):
    root = Path(cfg["data_root"]) / split
    if task == "real":
        cleaned = root / "cleaned.jsonl"
        return read_jsonl_pairs(root / "cipher.jsonl", cleaned if cleaned.exists() else None)
    limit = cfg["train"]["eval_rows"] if split == "validation" else None
    rows = read_jsonl_pairs(root / "cipher.jsonl", root / "cleaned.jsonl", limit=limit, seed=cfg["seed"])
    return make_rows(rows, task, cfg["seed"] + SPLIT_SEED_OFFSET[split])


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/config.yaml")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--heldout-dir")
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--task", default="real", choices=["real", *SYNTHETIC_TASKS])
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--device")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    load_dotenv()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    roll = os.environ.get("ROLL_NUMBER") or cfg.get("roll_number")
    if args.heldout and args.task in SYNTHETIC_TASKS:
        raise SystemExit(f"--heldout is not supported for synthetic task {args.task}; use --task real")
    if args.heldout and not roll:
        raise SystemExit("ROLL_NUMBER is not set; add it to .env, the environment, or roll_number in config/part1/config.yaml")
    heldout_root = Path(args.heldout_dir or cfg["heldout_dir"])
    if args.heldout and not (heldout_root / "cipher.jsonl").exists():
        raise SystemExit(f"{heldout_root / 'cipher.jsonl'} not found; set heldout_dir in config/part1/config.yaml or pass --heldout-dir")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_name = args.model or cfg["best_model"]
    model = load_model(checkpoint_path(cfg, args.task, model_name, args.local), device)
    tcfg = cfg["train"]
    output_dir, results_dir = Path(cfg["output_dir"]), Path(cfg["results_dir"])
    bf16 = bf16_enabled(device)
    if args.heldout:
        cleaned = heldout_root / "cleaned.jsonl"
        rows = read_jsonl_pairs(heldout_root / "cipher.jsonl", cleaned if cleaned.exists() else None)
        jobs = [("heldout", rows, output_dir / f"heldout_result_{roll}.jsonl")]
    elif args.task == "real":
        jobs = [(s, None, output_dir / f"{s}_decrypt.jsonl") for s in ("validation", "test")]
    else:
        jobs = [(s, None, output_dir / f"{args.task}_{s}_decrypt.jsonl") for s in ("validation", "test")]
    for split, rows, out_path in jobs:
        if rows is None:
            rows = split_rows(cfg, args.task, split)
        preds = predict_rows(model, rows, device, tcfg["max_tokens"], tcfg["eval_window"], tcfg["micro_rows"])
        write_predictions(out_path, rows, preds)
        if rows and rows[0]["text"] is not None:
            metrics_path = results_dir / f"eval_{args.task}_{model_name}_{split}.json"
            write_metrics(metrics_path, args.task, model_name, split, preds, rows, tcfg["max_len"], bf16)
        print(f"{split}: {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
