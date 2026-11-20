"""Training loop for part 2 (optimizer comparison on HAP-E NTP).

- Same model (dense 30M decoder), same data order, same token budget for all
  optimizers; only the optimizer (and its tuned hyperparameters) change.
- LR schedule: linear warmup + linear decay to 0 (assignment requires a
  constant or linear schedule). Warmup as a fraction of total steps, per
  optimizer, scaled from the benchmark paper's step-based warmups.
- Evaluation at 10% intervals of the token budget (+100%): validation NLL
  and generation BLEU (chunk 1 -> continuation vs human chunk 2).
- Per-step timing is logged (tokens/sec, EMA-smoothed); the dynamics CSV,
  best/final checkpoints, and the cross-optimizer comparison plot are saved.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..utils import setup_logger
from ..part1.config import TransformerConfig
from ..part1.model import TransformerLM
from . import data as D
from . import eval as E
from .optimizers import build_optimizer

# Warmup as a fraction of total steps. The benchmark paper sweeps step-based
# warmups (BSZ=128 sequences x ~2048 ctx ~= 262k tokens/step; ~10k steps per
# 1x-Chinchilla 130M run): AdamW/NadamW 2000 steps ~= 20%, Lion 2000 ~= 20%,
# Sophia 4000 ~= 40%, Muon 0.
WARMUP_FRAC = {"adamw": 0.20, "nadamw": 0.20, "lion": 0.20, "muon": 0.0, "sophia": 0.40}

ALL_OPTIMIZERS = ("adamw", "nadamw", "lion", "muon", "sophia")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def lr_mult(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup to 1.0, then linear decay to 0."""
    if warmup_steps <= 0:
        return max(0.0, 1.0 - step / max(1, total_steps))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return max(0.0, 1.0 - (step - warmup_steps) / max(1, total_steps - warmup_steps))


def train_one(cfg: dict, name: str, data: dict, out_root: Path, _logger=None) -> dict:
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Per-optimizer log file: the five optimizers run as independent SLURM array
    # tasks, and sharing out_root/train.log interleaves their lines mid-record.
    logger = setup_logger(f"part2.{name}", out_dir)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(cfg["seed"])

    tcfg = TransformerConfig.from_dict(cfg["model"])
    model = TransformerLM(tcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("[%s] params=%.2fM device=%s", name, n_params / 1e6, device)

    opt_cfg = dict(cfg["optimizers"][name])
    opt_batch = opt_cfg.pop("batch_size", cfg["model"]["batch_size"])
    warmup_frac = opt_cfg.pop("warmup_frac", WARMUP_FRAC.get(name, 0.2))
    n_ctx = tcfg.N_ctx
    tokens_per_step = opt_batch * n_ctx
    budget = data["token_budget"]
    total_steps = math.ceil(budget / tokens_per_step)
    warmup_steps = int(round(warmup_frac * total_steps))

    # Micro-batching: effective batch (opt_batch) is fixed; gradients are
    # accumulated over smaller micro-batches so a 256-seq step can run on an
    # 11 GB card (identical dynamics: same effective batch / LR per token).
    # Sophia cannot be micro-split (its double-backward HVP spans the whole
    # batch of the step) — it runs its own opt_batch as one forward graph.
    micro = int(cfg["model"].get("micro_batch_size") or opt_batch)
    accum = max(1, math.ceil(opt_batch / micro))
    use_amp = bool(cfg["model"].get("use_amp", False)) and device.type == "cuda"
    nll_batch = min(opt_batch, micro) if use_amp or accum > 1 else opt_batch

    opt = build_optimizer(name, model, opt_cfg)
    logger.info(
        "[%s] steps~%d warmup~%d batch=%d micro=%d accum=%d amp=%s tokens/step=%d budget=%d",
        name, total_steps, warmup_steps, opt_batch, micro, accum, use_amp,
        tokens_per_step, budget,
    )

    wandb_run = None
    if cfg.get("wandb", {}).get("enabled", False):
        try:
            import wandb
            wandb_run = wandb.init(
                project=cfg["wandb"].get("project", "anlp-assignment2"),
                entity=cfg["wandb"].get("entity", "irishbumfuzzle-team"),
                name=f"{cfg['wandb'].get('run_prefix', 'p2')}-{name}",
                group="part2-optimizers",
                tags=["part2", "optimizers", name] + cfg["wandb"].get("tags", []),
                config={**tcfg.to_dict(), **opt_cfg, "optimizer": name, "batch_size": opt_batch,
                        "budget": budget, "warmup_frac": warmup_frac, "warmup_steps": warmup_steps,
                        "total_steps": total_steps, "seed": cfg["seed"],
                        **{f"data/{k}": v for k, v in cfg["data"].items()},
                        **{f"eval/{k}": v for k, v in cfg["eval"].items()}},
                reinit=True,
            )
        except Exception as e:
            logger.warning("Failed to initialize wandb: %s", e)

    # Data: same dense block sequence for every optimizer (fixed seed).
    train_bank = D.read_bank(data["banks"]["train"])
    blocks = D.make_dense_blocks(train_bank, n_ctx, shuffle=True, seed=cfg["seed"])
    n_blocks = len(blocks)
    if n_blocks * n_ctx < budget:
        logger.warning(
            "[%s] one pass over the corpus (%d tokens) < budget (%d); "
            "repeating the pass", name, n_blocks * n_ctx, budget)

    eval_blocks = D.make_dense_blocks(D.read_bank(data["banks"]["eval"]), n_ctx,
                                      shuffle=False, seed=0)
    eval_every = cfg["eval"]["eval_every_frac"] * budget
    max_new_tokens = cfg["eval"]["max_new_tokens"]

    # LR schedule bookkeeping (per-group base lr so Muon's two groups scale
    # independently).
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]

    history: list[dict] = []
    tokens_seen = 0
    next_eval = 0  # first eval after step 1, then on the k * eval_every grid
    best_loss = float("inf")
    step = 0
    tps_ema = None
    t_start = time.perf_counter()

    while tokens_seen < budget:
        for bi in range(0, n_blocks, opt_batch):
            if tokens_seen >= budget:
                break
            chunk = torch.from_numpy(blocks[bi : bi + opt_batch]).long().to(device)
            # CUDA launches are async: without a sync on both sides, dt measures
            # kernel *enqueue* time. Sophia's step never forces a host sync, so
            # its unsynced tok/s read ~7x the true rate.
            _sync(device)
            t0 = time.perf_counter()
            # Set this step's lr before taking it (`step` is still 0-based here).
            # Setting it after opt.step() left step 1 at the full peak lr.
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_mult(step, warmup_steps, total_steps)

            if name == "sophia":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=use_amp):
                    opt.set_batch(chunk, chunk)
                    loss = opt.step()
            else:
                model.zero_grad(set_to_none=True)
                loss_sum, n_micro = 0.0, 0
                for i in range(accum):
                    i0, i1 = i * micro, min((i + 1) * micro, chunk.size(0))
                    if i0 >= chunk.size(0):
                        break
                    m = chunk[i0:i1]
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        enabled=use_amp):
                        loss, _, _ = model(m, m)
                        (loss / accum).backward()
                    loss_sum += float(loss.detach())
                    n_micro += 1
                opt.step()
                loss = torch.tensor(loss_sum / max(n_micro, 1))

            _sync(device)
            dt = time.perf_counter() - t0
            tps = chunk.numel() / max(dt, 1e-9)
            tps_ema = tps if tps_ema is None else 0.9 * tps_ema + 0.1 * tps
            tokens_seen += chunk.numel()  # the pass's last batch may be short
            step += 1

            if step % cfg["train"].get("log_every_steps", 25) == 0:
                logger.info(
                    "[%s] step=%d tok=%d/%d loss=%.4f lr=%.2e tok/s=%.0f elapsed=%.0fs",
                    name, step, tokens_seen, budget, float(loss),
                    opt.param_groups[0]["lr"], tps_ema, time.perf_counter() - t_start,
                )
                if wandb_run:
                    wandb_run.log({
                        "train/step": step,
                        "train/tokens_seen": tokens_seen,
                        "train/loss": float(loss),
                        "train/lr": opt.param_groups[0]["lr"],
                        "train/tokens_per_sec": tps_ema,
                    }, step=tokens_seen)

            if tokens_seen >= next_eval:
                next_eval = (tokens_seen // eval_every + 1) * eval_every
                vl = E.val_loss(model, eval_blocks, batch_size=nll_batch, device=device)
                bl = E.bleu_continuation(
                    model, data["tokenizer"], data["bleu_samples"],
                    max_new_tokens, batch_size=16, logger=logger,
                )
                row = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "val_loss": vl,
                    **bl,
                    "tokens_per_sec": tps_ema,
                }
                history.append(row)
                _append_csv(out_dir / "dynamics.csv", row)
                if wandb_run:
                    wandb_run.log({
                        "eval/step": step,
                        "eval/tokens_seen": tokens_seen,
                        "eval/val_loss": vl,
                        "eval/bleu": bl.get("bleu"),
                        "eval/bleu_100": bl.get("bleu_100"),
                        "eval/bleu_llm_100": bl.get("bleu_llm_100"),
                        "eval/tokens_per_sec": tps_ema,
                    }, step=tokens_seen)
                logger.info("[%s] EVAL @%d tok: %s", name, tokens_seen,
                            {k: round(v, 4) for k, v in row.items()})
                if vl < best_loss:
                    best_loss = vl
                    model.save(out_dir / "best")
                model.train()

    # final evaluation (100%)
    vl = E.val_loss(model, eval_blocks, batch_size=nll_batch, device=device)
    bl = E.bleu_continuation(model, data["tokenizer"], data["bleu_samples"],
                             max_new_tokens, batch_size=16, logger=logger)
    row = {"step": step, "tokens_seen": tokens_seen, "val_loss": vl,
           **bl, "tokens_per_sec": tps_ema}
    history.append(row)
    _append_csv(out_dir / "dynamics.csv", row)
    if wandb_run:
        wandb_run.log({
            "eval/step": step,
            "eval/tokens_seen": tokens_seen,
            "eval/val_loss": vl,
            "eval/bleu": bl.get("bleu"),
            "eval/bleu_100": bl.get("bleu_100"),
            "eval/tokens_per_sec": tps_ema,
        }, step=tokens_seen)
    model.save(out_dir / "final")

    E.plot_dynamics(out_dir / "dynamics.csv", out_dir / "dynamics.png", optimizer=name)
    result = {
        "optimizer": name,
        "params": n_params,
        "tokens_trained": tokens_seen,
        "steps": step,
        "val_loss": vl,
        **bl,
        "avg_tokens_per_sec": sum(h["tokens_per_sec"] for h in history) / len(history),
        "history": history,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=float))
    if wandb_run:
        wandb_run.summary.update({
            "final_val_loss": vl,
            "final_bleu_100": bl.get("bleu_100"),
            "avg_tokens_per_sec": result.get("avg_tokens_per_sec"),
            "total_params": n_params,
        })
        if (out_dir / "dynamics.png").exists():
            import wandb
            wandb_run.log({"dynamics_plot": wandb.Image(str(out_dir / "dynamics.png"))})
        wandb_run.finish()
    logger.info("[%s] done", name)
    return result


def _append_csv(path: Path, row: dict):
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def run(cfg: dict, optimizers: list[str], out_root: str | Path) -> dict[str, dict]:
    out_root = Path(out_root)
    logger = setup_logger("part2", out_root)
    data = D.build_part2_data(cfg, out_root / "shared", logger)
    logger.info("token budget = %d", data["token_budget"])
    results = {}
    for name in optimizers:
        results[name] = train_one(cfg, name, data, out_root, logger)
    # The five optimizers run as independent jobs (one GPU each), so the
    # comparison figure and summary are built from every result.json on disk,
    # not just this invocation's -- otherwise each job would overwrite them
    # with a single-optimizer plot.
    merged = {}
    for n in ALL_OPTIMIZERS:
        if n in results:
            merged[n] = results[n]
        elif (out_root / n / "result.json").exists():
            merged[n] = json.loads((out_root / n / "result.json").read_text())
    E.plot_final_comparison(merged, out_root / "final_comparison.png")
    summary = {
        n: {k: merged[n][k] for k in
            ("val_loss", "bleu_100", "avg_tokens_per_sec", "tokens_trained", "steps")}
        for n in merged
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    return results
