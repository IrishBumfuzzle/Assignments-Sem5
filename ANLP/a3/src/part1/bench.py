import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from src.part1.models import build_model, count_params
from src.part1.train import autocast_ctx, bf16_enabled

LENGTHS = [512, 2048, 8192, 13298]
TIMED = 3


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_inputs(length, device):
    return (
        torch.randint(0, 63, (1, length), device=device),
        torch.randint(0, 19, (1, length), device=device),
        torch.arange(length, device=device).unsqueeze(0),
        torch.tensor([length], device=device),
    )


def forward_once(model, inputs, device):
    with torch.no_grad(), autocast_ctx(device):
        model(*inputs)
    sync(device)


def measure(model, length, device):
    inputs = make_inputs(length, device)
    flops = model.flops(length)
    entry = {"length": length, "flops": flops, "flops_per_token": flops / length}
    try:
        forward_once(model, inputs, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(TIMED):
            start = time.perf_counter()
            forward_once(model, inputs, device)
            times.append(time.perf_counter() - start)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {**entry, "seconds": None, "tokens_per_sec": None, "peak_vram_mb": None, "error": "oom"}
    seconds = sum(times) / len(times)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return {**entry, "seconds": seconds, "tokens_per_sec": length / seconds, "peak_vram_mb": peak, "error": None}


def bench_model(name, kwargs, lengths, device):
    kwargs = {**kwargs, "checkpoint": False}
    if device.type != "cuda" and "compile_scan" in kwargs:
        kwargs["compile_scan"] = False
    model = build_model(name, **kwargs).to(device).eval()
    results = [measure(model, length, device) for length in lengths]
    out = {"kwargs": kwargs, "params": count_params(model), "results": results}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/config.yaml")
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--device")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(cfg["seed"])
    models = {}
    for name in cfg["models"]:
        models[name] = bench_model(name, cfg.get("model_kwargs", {}).get(name, {}), args.lengths, device)
        for r in models[name]["results"]:
            print(f"{name} L={r['length']} sec={r['seconds']} tok/s={r['tokens_per_sec']} vram_mb={r['peak_vram_mb']} err={r['error']}", flush=True)
    out_path = Path(cfg["results_dir"]) / "scaling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "device": str(device),
                "bf16": bf16_enabled(device),
                "peak_vram_includes_weights": True,
                "lengths": args.lengths,
                "warmup": 1,
                "timed": TIMED,
                "models": models,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
