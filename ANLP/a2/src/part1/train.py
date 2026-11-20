"""Training loop for part 1 (MoE translation model).

- Token-based budget (default 30M tokens) and token-based LR schedule
  (linear warmup + cosine decay to min_lr_ratio).
- MoE variants add the Switch-style load-balancing auxiliary loss
  (summed over layers, scaled by balance_coef).
- Periodic evaluation (ppl + greedy BLEU on the fixed test subset); the best
  checkpoint (by BLEU) and the final checkpoint are saved.
- MoE variants additionally save the expert-usage heatmap data + figure.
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

from ..utils import file_lock, setup_logger, timed
from . import data as D
from . import eval as E
from . import plot as P
from .config import TransformerConfig, apply_ffn_spec, validate_ffn_spec
from .model import TransformerLM
from .moe import set_token_mask
from .params import verify_param_counts

ALL_VARIANTS = ("dense", "moe_top1", "moe_top2", "moe_shared1_routed1", "moe_top2_wide")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(tokens: float, warmup: float, budget: float, peak: float, min_ratio: float) -> float:
    if warmup <= 0:
        progress = min(1.0, tokens / max(1.0, budget))
    elif tokens < warmup:
        return peak * tokens / warmup
    else:
        progress = min(1.0, (tokens - warmup) / max(1.0, budget - warmup))
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def prepare_shared(cfg: dict, shared_dir: Path, logger) -> dict:
    """Tokenizer + token banks + eval samples, cached on disk and shared by
    all five variants (they must see identical data)."""
    shared_dir.mkdir(parents=True, exist_ok=True)
    tcfg_raw = dict(cfg["model"])
    tcfg_raw.pop("ffn_variant", None)
    base_cfg = TransformerConfig.from_dict(tcfg_raw)

    # Concurrent variant runs share this directory; serialize asset builds
    # (a later process re-checks existence inside the lock and skips).
    tok_path = shared_dir / "tokenizer"
    if (tok_path / "tokenizer.json").exists():
        logger.info("reusing cached tokenizer at %s", tok_path)
        tokenizer = D.load_tokenizer(tok_path)
    else:
        with file_lock(shared_dir / ".lock_tokenizer"):
            if (tok_path / "tokenizer.json").exists():
                tokenizer = D.load_tokenizer(tok_path)
            else:
                tokenizer = D.build_tokenizer(
                    vocab_size=cfg["data"]["tokenizer_vocab_size"],
                    out_path=tok_path,
                    max_rows=cfg["data"].get("tokenizer_max_rows"),
                    logger=logger,
                )

    pad_id = tokenizer.token_to_id("<pad>")
    banks = {}
    for split in ("train", "test"):
        bank_dir = shared_dir / f"bank_{split}"
        if (bank_dir / "bank.npz").exists():
            logger.info("reusing cached bank[%s] at %s", split, bank_dir)
        else:
            with file_lock(shared_dir / f".lock_bank_{split}"):
                if not (bank_dir / "bank.npz").exists():
                    D.build_token_bank(tokenizer, split, bank_dir,
                                       max_rows=cfg["data"].get("bank_max_rows"),
                                       logger=logger)
        banks[split] = bank_dir

    samples_path = shared_dir / f"eval_samples_test_{cfg['eval']['test_samples']}.json"
    if not samples_path.exists():
        n = D.save_eval_samples("test", samples_path, cfg["eval"]["test_samples"])
        logger.info("saved %d eval samples", n)
    samples = D.load_eval_samples(samples_path)

    return {"tokenizer": tokenizer, "banks": banks, "samples": samples,
            "pad_id": pad_id, "base_cfg": base_cfg}


def train_variant(cfg: dict, variant: str, out_root: Path, shared: dict) -> dict:
    out_dir = out_root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"part1.{variant}", out_dir)

    set_seed(cfg["seed"])
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    tcfg = TransformerConfig.from_dict({**shared["base_cfg"].to_dict(), "ffn_variant": variant})
    apply_ffn_spec(tcfg)  # per-variant expert topology (single source of truth)
    validate_ffn_spec(tcfg)
    n_ctx = tcfg.N_ctx
    pad_id = shared["pad_id"]
    tokenizer = shared["tokenizer"]
    samples = shared["samples"]

    # -- model + parameter budget ------------------------------------------
    model = TransformerLM(tcfg).to(device)
    counts = verify_param_counts(model, tcfg)
    logger.info("params: %s", counts)

    wandb_run = None
    if cfg.get("wandb", {}).get("enabled", False):
        try:
            import wandb
            wandb_run = wandb.init(
                project=cfg["wandb"].get("project", "anlp-assignment2"),
                entity=cfg["wandb"].get("entity", "irishbumfuzzle-team"),
                name=f"{cfg['wandb'].get('run_prefix', 'p1')}-{variant}",
                group="part1-moe",
                tags=["part1", "moe", variant] + cfg["wandb"].get("tags", []),
                config={**tcfg.to_dict(), **cfg["model"]["train"], "budget": cfg["data"]["token_budget"], "variant": variant},
                reinit=True,
            )
        except Exception as e:
            logger.warning("Failed to initialize wandb: %s", e)

    # -- optimizer + schedule ------------------------------------------------
    mc = cfg["model"]["train"]
    peak_lr = mc["lr"]
    budget = cfg["data"]["token_budget"]
    warmup = mc["warmup_tokens"]
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=peak_lr,
        betas=tuple(mc["betas"]),
        eps=mc["eps"],
        weight_decay=mc["weight_decay"],
    )
    grad_clip = mc["max_grad_norm"]
    balance_coef = cfg["moe"]["balance_coef"] if variant != "dense" else 0.0

    # -- data ----------------------------------------------------------------
    eff_batch = cfg["model"]["batch_size"]
    # Micro-batching: the effective batch (eff_batch) is kept fixed; when it
    # does not fit in VRAM, gradients are accumulated over `accum` smaller
    # micro-batches (identical dynamics: same effective batch, same LR per
    # tokens, same update). use_amp = bf16 autocast with fp32 master weights.
    micro = int(cfg["model"].get("micro_batch_size") or eff_batch)
    accum = max(1, math.ceil(eff_batch / micro))
    use_amp = bool(cfg["model"].get("use_amp", False)) and device.type == "cuda"
    if accum > 1 or use_amp:
        logger.info("micro-batching: eff=%d micro=%d accum=%d amp=%s",
                    eff_batch, micro, accum, use_amp)
    loader = D.make_dataloader(
        shared["banks"]["train"],
        n_ctx=n_ctx,
        batch_size=eff_batch,
        pad_id=pad_id,
        shuffle=True,
        seed=cfg["seed"],
        num_workers=cfg["data"].get("num_workers", 2),
        # Packed blocks are 100% real tokens (see data.build_packed_blocks):
        # ~6x more data per step at N_ctx=256, and every pair gets a real <eos>
        # so the model learns to terminate.
        pack=cfg["data"].get("pack", False),
        eos_id=tokenizer.token_to_id("<eos>"),
    )

    # -- training loop ---------------------------------------------------------
    eval_every = cfg["eval"]["eval_every_tokens"]
    max_new_tokens = cfg["eval"]["max_new_tokens"]
    history: list[dict] = []
    tokens_seen = 0
    last_eval_at = -10**18
    best_bleu = -1.0
    step = 0
    t0 = time.perf_counter()
    running_loss = 0.0
    running_bal = 0.0
    # running_* accumulate only over the window since the last log line, so
    # they must be divided by that window -- not by the cumulative `step`.
    steps_since_log = 0

    logger.info(
        "start: variant=%s budget=%d tokens batch=%d n_ctx=%d device=%s",
        variant, budget, cfg["model"]["batch_size"], n_ctx, device,
    )
    while tokens_seen < budget:
        for inp, labels, lens in loader:
            if tokens_seen >= budget:
                break
            inp, labels = inp.to(device), labels.to(device)
            model.train()
            # Set the lr for THIS step before taking it; setting it afterwards
            # leaves step 1 at the full peak lr and skips warmup. The schedule is
            # read at the step's END token count so step 1 is not lr=0.
            step_tokens = tokens_seen + int(lens.sum().item())
            for g in opt.param_groups:
                g["lr"] = lr_at(step_tokens, warmup, budget, peak_lr, mc["min_lr_ratio"])
            opt.zero_grad(set_to_none=True)
            n_micro = 0
            loss_sum, bal_sum = 0.0, 0.0
            for i in range(accum):
                i0, i1 = i * micro, min((i + 1) * micro, inp.size(0))
                if i0 >= inp.size(0):
                    break
                # Sequences are padded to N_ctx and are far shorter than it, so
                # without this the load-balance statistics are dominated by pad
                # positions rather than real tokens.
                set_token_mask(model, labels[i0:i1] != -100)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=use_amp):
                    loss, _, _ = model(inp[i0:i1], labels[i0:i1])
                    bal = None
                    if balance_coef > 0:
                        moe_layers = [m for m in model.modules()
                                      if hasattr(m, "last_balance_loss")]
                        bal = torch.stack([m.last_balance_loss for m in moe_layers]).mean()
                        loss = loss + balance_coef * bal
                    (loss / accum).backward()
                loss_sum += float(loss.detach())
                if bal is not None:
                    bal_sum += float(bal.detach())
                n_micro += 1
                set_token_mask(model, None)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            n_tok = int(lens.sum().item())
            tokens_seen += n_tok
            step += 1
            steps_since_log += 1
            running_loss += loss_sum / max(n_micro, 1)
            if balance_coef > 0:
                running_bal += bal_sum / max(n_micro, 1)

            if step % cfg["train"].get("log_every_steps", 20) == 0:
                el = time.perf_counter() - t0
                avg_loss = running_loss / max(steps_since_log, 1)
                logger.info(
                    "step=%d tok=%d/%d loss=%.4f%s lr=%.2e tok/s=%.0f elapsed=%.0fs",
                    step, tokens_seen, budget, avg_loss,
                    f" bal={running_bal / max(steps_since_log, 1):.4f}" if bal is not None else "",
                    opt.param_groups[0]["lr"], tokens_seen / el, el,
                )
                if wandb_run:
                    step_data = {
                        "train/step": step,
                        "train/tokens_seen": tokens_seen,
                        "train/loss": avg_loss,
                        "train/lr": opt.param_groups[0]["lr"],
                        "train/tokens_per_sec": tokens_seen / el,
                    }
                    if bal is not None:
                        step_data["train/balance_loss"] = running_bal / max(steps_since_log, 1)
                    wandb_run.log(step_data, step=tokens_seen)
                running_loss, running_bal, steps_since_log = 0.0, 0.0, 0

            if tokens_seen - last_eval_at >= eval_every:
                last_eval_at = tokens_seen
                metrics = E.evaluate(
                    model, tokenizer, samples, max_new_tokens,
                    gen_batch_size=cfg["eval"].get("gen_batch_size", 16),
                    nll_batch_size=cfg["eval"].get("nll_batch_size", 32),
                    logger=logger,
                )
                metrics["tokens_seen"] = tokens_seen
                history.append(metrics)
                _save_history(out_dir, history)
                if wandb_run:
                    wandb_run.log({
                        "eval/tokens_seen": tokens_seen,
                        "eval/bleu": metrics["bleu"],
                        "eval/bleu_100": metrics["bleu_100"],
                        "eval/ppl": metrics["ppl"],
                        "eval/ppl_macro": metrics["ppl_macro"],
                    }, step=tokens_seen)
                logger.info("EVAL @%d: %s", tokens_seen,
                            {k: round(v, 4) for k, v in metrics.items() if k != "tokens_seen"})
                if metrics["bleu"] > best_bleu:
                    best_bleu = metrics["bleu"]
                    model.save(out_dir / "best")
                    logger.info("saved best (bleu=%.4f)", best_bleu)
                model.train()

    # -- final ------------------------------------------------------------------
    final_metrics = E.evaluate(
        model, tokenizer, samples, max_new_tokens,
        gen_batch_size=cfg["eval"].get("gen_batch_size", 16),
        nll_batch_size=cfg["eval"].get("nll_batch_size", 32),
        logger=logger,
    )
    final_metrics["tokens_seen"] = tokens_seen
    history.append(final_metrics)
    _save_history(out_dir, history)
    if wandb_run:
        wandb_run.log({"eval/tokens_seen": tokens_seen,
                       **{f"eval/{k}": final_metrics[k]
                          for k in ("bleu", "bleu_100", "ppl", "ppl_macro") if k in final_metrics}},
                      step=tokens_seen)
    model.save(out_dir / "final")
    if best_bleu > 0 and not (out_dir / "best" / "model.pt").exists():
        model.save(out_dir / "best")

    # expert usage heatmap (MoE variants only)
    if variant != "dense":
        usage = E.collect_expert_usage(model, tokenizer, samples,
                                       batch_size=cfg["eval"].get("nll_batch_size", 32))
        torch.save(usage, out_dir / "expert_usage.pt")
        P.expert_usage_heatmap(usage, out_dir / "expert_usage_heatmap.png",
                               title=f"Expert usage per input language ({variant})")
        logger.info("saved expert usage heatmap")

    result = {
        "variant": variant,
        "params": counts,
        "final": final_metrics,
        "best_bleu_seen": best_bleu,
        "history": history,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=float))
    if wandb_run:
        wandb_run.summary.update({
            "final_bleu_100": final_metrics.get("bleu_100"),
            "final_ppl": final_metrics.get("ppl"),
            "final_ppl_macro": final_metrics.get("ppl_macro"),
            "total_params": counts.get("total_params"),
            "active_params": counts.get("active_params"),
        })
        if (out_dir / "expert_usage_heatmap.png").exists():
            import wandb
            wandb_run.log({"expert_usage_heatmap": wandb.Image(str(out_dir / "expert_usage_heatmap.png"))})
        wandb_run.finish()
    logger.info("done: %s", out_dir)
    return result


def _save_history(out_dir: Path, history: list[dict]):
    if not history:
        return
    keys = []
    for h in history:
        for k in h:
            if k not in keys:
                keys.append(k)
    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for h in history:
            w.writerow(h)


def run(cfg: dict, variants: list[str], out_root: str | Path) -> dict[str, dict]:
    out_root = Path(out_root)
    root_logger = setup_logger("part1", out_root)
    results = {}
    shared = prepare_shared(cfg, out_root / "shared", root_logger)
    for v in variants:
        assert v in ALL_VARIANTS, f"unknown variant {v!r}"
        results[v] = train_variant(cfg, v, out_root, shared)
    # Cross-variant plot. The five variants run as independent jobs (one GPU
    # each), so this is drawn from every result.json present on disk -- not
    # just the variants of this invocation, which would otherwise overwrite
    # the figure with a single-bar plot.
    finals = {}
    for v in ALL_VARIANTS:
        if v in results:
            finals[v] = results[v]["final"]
        elif (out_root / v / "result.json").exists():
            finals[v] = json.loads((out_root / v / "result.json").read_text())["final"]
    if finals:
        P.variant_metrics(finals, out_root / "variant_metrics.png")
    return results
