import argparse
import contextlib
import json
import math
import os
import random
import time
from itertools import count
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from src.part1.data import (
    BASE_PAD,
    FILLER,
    TARGET_PAD,
    CipherDataset,
    collate,
    decode_plain,
    length_batches,
    parse_cipher,
    read_jsonl_pairs,
)
from src.part1.metrics import compute_metrics, position_accuracy
from src.part1.models import MODELS, build_model, count_params
from src.part1.synthetic import K, make_rows

LOG_EVERY = 20
PAD_MULTIPLE = 64
DISTANCE_EDGES = (8, 16, 32, 64, 128, 256, 512, 1024)
SYNTHETIC_TASKS = ("s0", "s1")
PAD_VALUES = {"b": BASE_PAD, "q": 0, "pos": 0, "y": TARGET_PAD}


def row_length(row):
    cipher = row["cipher"]
    return len(cipher) - sum(cipher.count(c) for c in FILLER)


def padded_length(n):
    return -(-n // PAD_MULTIPLE) * PAD_MULTIPLE


def collate_padded(items):
    batch = collate(items)
    extra = padded_length(batch["b"].shape[1]) - batch["b"].shape[1]
    for k, v in PAD_VALUES.items():
        batch[k] = F.pad(batch[k], (0, extra), value=v)
    return batch


def lr_factor(step, warmup, total, floor=0.1):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def build_optimizer(model, cfg):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim < 2 or "emb" in name or name.endswith("A_log"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), fused=fused)


def bf16_enabled(device):
    return device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)


def autocast_ctx(device):
    if bf16_enabled(device):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def row_windows(row, window):
    b_ids, q_ids = parse_cipher(row["cipher"])
    length = len(b_ids)
    step = window or length
    items = []
    for start in range(0, length, max(step, 1)):
        end = min(start + step, length)
        items.append(
            {
                "b": torch.tensor(b_ids[start:end], dtype=torch.long),
                "q": torch.tensor(q_ids[start:end], dtype=torch.long),
                "pos": torch.arange(start, end, dtype=torch.long),
                "y": torch.full((end - start,), TARGET_PAD, dtype=torch.long),
                "length": length,
            }
        )
    return items


@torch.no_grad()
def predict_rows(model, rows, device, max_tokens, window, micro_rows=64):
    was_training = model.training
    model.eval()
    owners, items = [], []
    for r, row in enumerate(rows):
        for item in row_windows(row, window):
            owners.append(r)
            items.append(item)
    pieces = [[] for _ in rows]
    for idx in length_batches([padded_length(it["b"].numel()) for it in items], max_tokens, shuffle=False, seed=0):
        batch = collate_padded([items[i] for i in idx])
        with autocast_ctx(device):
            logits = torch.cat(
                [
                    model(*(batch[k][i : i + micro_rows].to(device) for k in ("b", "q", "pos", "length")))
                    for i in range(0, batch["b"].shape[0], micro_rows)
                ]
            )
        ids = logits.argmax(-1).cpu()
        for row_i, i in enumerate(idx):
            pieces[owners[i]].append((int(items[i]["pos"][0]), decode_plain(ids[row_i, : batch["n"][row_i]].tolist())))
    model.train(was_training)
    return ["".join(text for _, text in sorted(p)) for p in pieces]


def task_metrics(preds, golds, task, short_limit):
    metrics = compute_metrics(preds, golds)
    for name, keep in (("short", lambda n: n <= short_limit), ("long", lambda n: n > short_limit)):
        sel = [(p, g) for p, g in zip(preds, golds) if keep(len(p))]
        metrics[f"char_acc_{name}"] = compute_metrics(*zip(*sel))["char_acc"] if sel else None
    if task in SYNTHETIC_TASKS:
        sel = [(p[K:], g[K:]) for p, g in zip(preds, golds) if len(g) > K]
        metrics["char_acc_postcrib"] = compute_metrics(*zip(*sel))["char_acc"] if sel else None
        metrics["acc_by_distance"] = position_accuracy(preds, golds, K, DISTANCE_EDGES)
    return metrics


def evaluate(model, rows, max_tokens, device, micro_rows, window, short_limit, task=None):
    preds = predict_rows(model, rows, device, max_tokens, window, micro_rows)
    return task_metrics(preds, [r["text"] for r in rows], task, short_limit)


def flatten_metrics(metrics):
    flat = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            for label, bin_ in v.items():
                if bin_["acc"] is not None:
                    flat[f"{k}/{label}"] = bin_["acc"]
        elif v is not None:
            flat[k] = v
    return flat


class EpochBatches:
    def __init__(self, lengths, max_tokens, seed):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.seed = seed

    def __iter__(self):
        n = len(self.lengths)
        for epoch in count():
            perm = random.Random(self.seed + epoch).sample(range(n), n)
            order = length_batches([self.lengths[i] for i in perm], self.max_tokens, shuffle=True, seed=self.seed + epoch)
            for batch in order:
                yield [perm[i] for i in batch]


def batch_stream(rows, crop, cfg, seed, max_len=None):
    max_len = max_len or cfg["max_len"]
    dataset = CipherDataset(rows, max_len=max_len, crop=crop)
    lengths = [padded_length(min(row_length(r), max_len)) for r in rows]
    workers = cfg["num_workers"]
    loader = DataLoader(
        dataset,
        batch_sampler=EpochBatches(lengths, cfg["max_tokens"], seed),
        collate_fn=collate_padded,
        num_workers=workers,
        multiprocessing_context="fork" if workers > 0 else None,
    )
    return iter(loader)


def accumulate_grads(model, batch, micro_rows, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    n_valid = max(int((batch["y"] != TARGET_PAD).sum()), 1)
    total = 0.0
    for i in range(0, batch["b"].shape[0], micro_rows):
        sl = slice(i, i + micro_rows)
        with autocast_ctx(device):
            logits = model(batch["b"][sl], batch["q"][sl], batch["pos"][sl], batch["length"][sl])
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), batch["y"][sl].reshape(-1), ignore_index=TARGET_PAD, reduction="sum"
        ) / n_valid
        loss.backward()
        total += loss.item()
    return total


def start_wandb(project, name, config):
    key = os.environ.get("WANDB_KEY")
    if not key:
        return None
    try:
        import wandb

        if os.environ.get("WANDB_MODE") != "offline":
            wandb.login(key=key)
        return wandb.init(project=project, name=name, config=config, reinit="finish_previous")
    except Exception as e:
        print(f"wandb disabled: {type(e).__name__}")
        return None


def push_checkpoint(path, task, model_name, repo):
    key = os.environ.get("HUGGINGFACE_KEY")
    if not key or not repo:
        print("hf push skipped: HUGGINGFACE_KEY or hub_repo not set")
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=key)
        api.create_repo(repo, exist_ok=True)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=f"{task}/{model_name}.pt", repo_id=repo)
    except Exception as e:
        print(f"hf push failed: {type(e).__name__}: {e}")


def result_path(results_dir, task, model_name, seed):
    return Path(results_dir) / f"train_{task}_{model_name}_s{seed}.json"


def resolve_steps(tcfg, task, override=None):
    if override is not None:
        return override
    return tcfg.get("steps_by_task", {}).get(task, tcfg["steps"])


def train_one(
    task,
    model_name,
    cfg,
    out_dirs,
    train_rows,
    val_rows,
    model_kwargs_override=None,
    device=None,
    use_wandb=False,
    push=False,
    seed=None,
    steps=None,
):
    tcfg = cfg["train"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed = cfg["seed"] if seed is None else seed
    default_seed = seed == cfg["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    steps = tcfg["steps"] if steps is None else steps
    crop = tcfg.get("crop_by_task", {}).get(task, "head")
    stream = batch_stream(train_rows, crop, tcfg, seed, tcfg.get("max_len_by_task", {}).get(task))
    kwargs = {**cfg.get("model_kwargs", {}).get(model_name, {}), "checkpoint": tcfg["checkpoint"]}
    kwargs.update(model_kwargs_override or {})
    model = build_model(model_name, **kwargs).to(device)
    params = count_params(model)
    warmup = min(tcfg["warmup"], max(1, steps // 10))
    opt = build_optimizer(model, tcfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warmup, steps))
    ckpt_name = f"{task}_{model_name}.pt" if default_seed else f"{task}_{model_name}_s{seed}.pt"
    ckpt_path = Path(out_dirs["checkpoint_dir"]) / ckpt_name
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    Path(out_dirs["results_dir"]).mkdir(parents=True, exist_ok=True)
    wandb_config = {"task": task, "model": model_name, "seed": seed, "kwargs": kwargs, **tcfg, "steps": steps}
    run = start_wandb(cfg["wandb_project"], f"{task}_{model_name}_s{seed}", wandb_config) if use_wandb else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best = {"char_acc": -1.0, "step": 0, "metrics": None}
    losses = []
    train_time = 0.0
    window_start = time.perf_counter()
    window_tokens = 0
    real_tokens = 0
    model.train()

    def run_eval(step):
        eval_start = time.perf_counter()
        metrics = evaluate(
            model, val_rows, tcfg["max_tokens"], device, tcfg["micro_rows"], tcfg["eval_window"], tcfg["max_len"], task
        )
        eval_sec = time.perf_counter() - eval_start
        print(f"[{task}/{model_name}] step {step} eval {eval_sec:.1f}s char_acc {metrics['char_acc']:.4f} word_acc {metrics['word_acc']:.4f} short {metrics['char_acc_short']} long {metrics['char_acc_long']}", flush=True)
        if run is not None:
            run.log({f"eval/{k}": v for k, v in flatten_metrics(metrics).items()}, step=step)
        if metrics["char_acc"] > best["char_acc"]:
            best.update(char_acc=metrics["char_acc"], step=step, metrics=metrics)
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"model": model_name, "task": task, "kwargs": kwargs, "state_dict": state}, ckpt_path)

    try:
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            batch = next(stream)
            opt.zero_grad(set_to_none=True)
            step_loss = accumulate_grads(model, batch, tcfg["micro_rows"], device)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            sched.step()
            losses.append(step_loss)
            step_tokens = int(batch["n"].sum())
            window_tokens += step_tokens
            real_tokens += step_tokens
            train_time += time.perf_counter() - t0
            if step % LOG_EVERY == 0 or step == steps:
                now = time.perf_counter()
                tps = window_tokens / (now - window_start)
                lr = sched.get_last_lr()[0]
                print(f"[{task}/{model_name}] step {step}/{steps} loss {losses[-1]:.4f} lr {lr:.2e} tok/s {tps:.0f}", flush=True)
                if run is not None:
                    run.log({"train/loss": losses[-1], "train/lr": lr, "train/tokens_per_sec": tps}, step=step)
                window_start, window_tokens = now, 0
            if step % tcfg["eval_every"] == 0 and step != steps:
                run_eval(step)
                window_start = time.perf_counter()
        run_eval(steps)
    finally:
        if run is not None:
            run.finish()
    k = min(5, steps)
    result = {
        "task": task,
        "model": model_name,
        "kwargs": kwargs,
        "seed": seed,
        "bf16": bf16_enabled(device),
        "steps": steps,
        "real_tokens_total": real_tokens,
        "real_tokens_per_step": real_tokens / steps,
        "warmup": warmup,
        "best_step": best["step"],
        "best_metrics": best["metrics"],
        "params": params,
        "flops_1024": model.flops(1024),
        "loss_first": sum(losses[:k]) / k,
        "loss_last": sum(losses[-k:]) / k,
        "sec_per_step": train_time / steps,
        "peak_mem_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "checkpoint": str(ckpt_path),
    }
    with open(result_path(out_dirs["results_dir"], task, model_name, seed), "w") as f:
        json.dump(result, f, indent=2)
    if push and default_seed:
        push_checkpoint(ckpt_path, task, model_name, cfg.get("hub_repo"))
    return result


def load_real_rows(cfg):
    root = Path(cfg["data_root"])
    tcfg = cfg["train"]
    train = read_jsonl_pairs(
        root / "train" / "cipher.jsonl", root / "train" / "cleaned.jsonl", limit=tcfg["max_train_rows"], seed=cfg["seed"]
    )
    val = read_jsonl_pairs(
        root / "validation" / "cipher.jsonl", root / "validation" / "cleaned.jsonl", limit=tcfg["eval_rows"], seed=cfg["seed"]
    )
    return train, val


def task_rows(task, real_train, real_val, seed):
    if task == "real":
        return real_train, real_val
    return make_rows(real_train, task, seed), make_rows(real_val, task, seed + 1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/part1/config.yaml")
    parser.add_argument("--model", default="all", choices=[*MODELS, "all"])
    parser.add_argument("--task", default="all", choices=["real", "s0", "s1", "all"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--max-train-rows", type=int)
    parser.add_argument("--device")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    load_dotenv()
    torch._dynamo.config.recompile_limit = 64
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.max_train_rows is not None:
        cfg["train"]["max_train_rows"] = args.max_train_rows
    tasks = cfg["tasks"] if args.task == "all" else [args.task]
    models = cfg["models"] if args.model == "all" else [args.model]
    out_dirs = {"checkpoint_dir": cfg["checkpoint_dir"], "results_dir": cfg["results_dir"]}
    seed = cfg["seed"] if args.seed is None else args.seed
    real_train, real_val = load_real_rows(cfg)
    for task in tasks:
        train_rows, val_rows = task_rows(task, real_train, real_val, cfg["seed"])
        for model_name in models:
            existing = result_path(out_dirs["results_dir"], task, model_name, seed)
            if args.skip_existing and existing.exists():
                print(f"skip {task}/{model_name} seed {seed}: {existing} exists")
                continue
            train_one(
                task,
                model_name,
                cfg,
                out_dirs,
                train_rows,
                val_rows,
                device=args.device,
                use_wandb=not args.no_wandb,
                push=args.push,
                seed=seed,
                steps=resolve_steps(cfg["train"], task, args.steps),
            )


if __name__ == "__main__":
    main()
