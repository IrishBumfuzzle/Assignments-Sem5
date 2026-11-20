import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from dotenv import load_dotenv

from src.part2 import train as train_mod

METRICS = ("accuracy", "precision", "recall", "f1")
OUTPUT_NAMES = {"root_mlp": "mlp"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part2/config.yaml")
    parser.add_argument("--ta", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--only", choices=["comparison", "ablation"])
    return parser.parse_args(argv)


def summarize(runs):
    out = {"n": len(runs)}
    for m in METRICS:
        values = np.array([r[m] for r in runs])
        out[m] = {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
    return out


def write_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg["train"], sort_keys=True).encode()).hexdigest()[:12]


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def build_results(summary):
    def means(cell):
        return {m: cell[m]["mean"] for m in METRICS}

    results = {}
    if "comparison" in summary:
        results["part_a"] = {OUTPUT_NAMES.get(k, k): means(v) for k, v in summary["comparison"].items()}
    if "ablation" in summary:
        results["part_b"] = {k: means(v) for k, v in summary["ablation"].items()}
    return results


class Runner:
    def __init__(self, cfg, runs_dir, device, skip_existing, use_wandb):
        self.cfg = cfg
        self.runs_dir = runs_dir
        self.device = device
        self.skip_existing = skip_existing
        self.use_wandb = use_wandb
        self.config_hash = config_hash(cfg)
        self.memo = {}
        self.cache = (None, None)

    def datasets(self, feature):
        if self.cache[0] != feature:
            self.cache = (None, None)
            self.cache = (feature, train_mod.load_datasets(self.cfg, feature))
        return self.cache[1]

    def get(self, exp, model, feature, seed):
        key = (model, feature, seed)
        if key in self.memo:
            return self.memo[key]
        path = self.runs_dir / f"{model}_{feature}_s{seed}.json"
        stored = json.loads(path.read_text()) if self.skip_existing and path.exists() else None
        if stored is not None and stored.get("config_hash") == self.config_hash:
            print(f"skip {model}/{feature}/s{seed}: {path} exists")
            result = stored
        else:
            if stored is not None:
                print(f"stale {model}/{feature}/s{seed}: config hash mismatch, retraining")
            result = train_mod.run_one(
                model, feature, seed, self.cfg, self.device, self.datasets(feature), exp=exp, use_wandb=self.use_wandb
            )
            result = {"model": model, "feature": feature, "seed": seed, "config_hash": self.config_hash, **result}
            write_json(path, result)
            print(f"{exp} {model}/{feature}/s{seed}: f1={result['f1']:.4f} best_epoch={result['best_epoch']}")
        self.memo[key] = result
        return result

    def comparison(self):
        feature = self.cfg["comparison"]["feature"]
        return {
            model: summarize([self.get("comparison", model, feature, s) for s in self.cfg["seeds"]])
            for model in self.cfg["comparison"]["models"]
        }

    def ablation(self):
        model = self.cfg["ablation"]["model"]
        return {
            feature: summarize([self.get("ablation", model, feature, s) for s in self.cfg["seeds"]])
            for feature in self.cfg["ablation"]["features"]
        }


def main(argv=None):
    args = parse_args(argv)
    load_dotenv()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    suffix = "_ta" if args.ta else ""
    results_dir, output_dir = Path(cfg["results_dir"]), Path(cfg["output_dir"])
    runs_dir = results_dir / f"runs{suffix}"
    runs_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    runner = Runner(cfg, runs_dir, device, args.skip_existing, not (args.no_wandb or args.ta))
    summary_path = results_dir / f"summary{suffix}.json"
    summary = read_json(summary_path)
    if summary.get("config_hash") != runner.config_hash:
        summary = {"config_hash": runner.config_hash}
    if args.only in (None, "comparison"):
        summary["comparison"] = runner.comparison()
    if args.only in (None, "ablation"):
        summary["ablation"] = runner.ablation()
    write_json(summary_path, summary)
    write_json(output_dir / f"results{suffix}.json", build_results(summary))


if __name__ == "__main__":
    main()
