"""Evaluation for part 1: translation (greedy, KV-cached, batched),
target-region perplexity, corpus BLEU, and expert-usage collection for the
language-specialization heatmap.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import data as D
from .moe import MoE


def _device(model) -> torch.device:
    return next(model.parameters()).device


def _special_ids(tokenizer) -> dict:
    return {
        "pad": tokenizer.token_to_id("<pad>"),
        "eos": tokenizer.token_to_id("<eos>"),
        "en": tokenizer.token_to_id("<en>"),
    }


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int = 16,
    logger=None,
    max_prompt_len: int | None = None,
) -> list[str]:
    """Greedy translation of a batch of prompts.

    Prompts are already rendered ("<vi> src <en>" / "<ja> src <en>").
    Left-padded batching + KV cache; each sequence stops at <eos>.
    """
    model.eval()
    device = _device(model)
    ids = _special_ids(tokenizer)
    n_ctx = model.config.N_ctx
    results: list[str] = []

    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = [tokenizer.encode(p).ids for p in chunk]
        # Drop far-left context if too long. Callers that generate past the
        # prompt pass max_prompt_len = n_ctx - max_new_tokens so no generated
        # token lands on a position the model never trained on.
        keep = n_ctx if max_prompt_len is None else min(n_ctx, max_prompt_len)
        enc = [e[-keep:] for e in enc]
        Lmax = max(len(e) for e in enc)
        input_ids = torch.full((len(chunk), Lmax), ids["pad"], dtype=torch.long)
        for j, e in enumerate(enc):
            input_ids[j, Lmax - len(e) :] = torch.tensor(e, dtype=torch.long)
        input_ids = input_ids.to(device)
        # Left-padded batch: the pad keys must be hidden from attention, and the
        # mask has to grow by one real position per generated token.
        key_mask = (input_ids != ids["pad"])

        _, logits, past = model(input_ids, use_cache=True, attention_mask=key_mask)
        done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
        generated: list[list[int]] = [[] for _ in chunk]
        for _ in range(max_new_tokens):
            if done.all():
                break
            next_tok = logits[:, -1, :].argmax(dim=-1)  # (B,)
            for j in range(len(chunk)):
                if not done[j]:
                    generated[j].append(int(next_tok[j]))
            done |= next_tok == ids["eos"]
            key_mask = torch.cat(
                [key_mask, torch.ones(len(chunk), 1, dtype=torch.bool, device=device)], dim=1
            )
            _, logits, past = model(next_tok.unsqueeze(1), past=past, use_cache=True,
                                    attention_mask=key_mask)
        past = None  # free cache

        for j, toks in enumerate(generated):
            if ids["eos"] in toks:
                toks = toks[: toks.index(ids["eos"])]
            text = tokenizer.decode(toks, skip_special_tokens=True)
            results.append(text.strip())
        if logger and (i // batch_size) % 20 == 0:
            logger.info("generated %d/%d", min(i + batch_size, len(prompts)), len(prompts))
    return results


@torch.no_grad()
def target_perplexity(
    model,
    tokenizer,
    samples: list[dict],
    batch_size: int = 32,
    logger=None,
) -> dict:
    """Perplexity of the *target* region only (tokens after the <en> tag),
    teacher-forced on "<lang> src <en> tgt" sequences.

    Returns corpus ppl (exp of the mean per-token NLL) and the macro average
    of per-sample ppls.
    """
    model.eval()
    device = _device(model)
    ids = _special_ids(tokenizer)
    n_ctx = model.config.N_ctx

    total_nll, total_tok = 0.0, 0
    per_sample_ppl: list[float] = []
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        rendered = [D.render_pair(s["lang"], s["source"], s["target"]) for s in batch]
        full = [tokenizer.encode(r).ids for r in rendered]
        # position of the <en> tag in the *untruncated* encoding; -1 if the
        # tag lies beyond n_ctx (target region unmeasurable -> skipped)
        en_pos = [e.index(ids["en"]) if ids["en"] in e else -1 for e in full]
        enc = [e[:n_ctx] for e in full]
        Lmax = max(len(e) for e in enc)
        input_ids = torch.full((len(batch), Lmax), ids["pad"], dtype=torch.long)
        for j, e in enumerate(enc):
            input_ids[j, : len(e)] = torch.tensor(e, dtype=torch.long)
        input_ids = input_ids.to(device)

        _, logits, _ = model(input_ids)
        logp = F.log_softmax(logits, dim=-1)  # (B, L, V)
        # NLL of token at position q (q>=1): -logp[q-1, token_q]
        tok = input_ids[:, 1:]  # (B, L-1)
        nll = -logp[:, :-1, :].gather(-1, tok.unsqueeze(-1)).squeeze(-1)  # (B, L-1)
        lens = torch.tensor([len(e) for e in enc], device=device)
        q = torch.arange(1, Lmax, device=device).unsqueeze(0)  # token index
        en = torch.tensor(en_pos, device=device).unsqueeze(1)
        mask = (q > en) & (q < lens.unsqueeze(1)) & (en >= 0)  # target tokens only
        nll = nll * mask
        per = nll.sum(1) / mask.sum(1).clamp(min=1)
        per_sample_ppl.extend([float(torch.exp(p).item()) for p in per])
        total_nll += float(nll.sum().item())
        total_tok += int(mask.sum().item())
    ppl_corpus = float(torch.exp(torch.tensor(total_nll / max(total_tok, 1))).item())
    ppl_macro = float(sum(per_sample_ppl) / max(len(per_sample_ppl), 1))
    if logger:
        logger.info("ppl: corpus=%.3f macro=%.3f (tok=%d)", ppl_corpus, ppl_macro, total_tok)
    return {"ppl": ppl_corpus, "ppl_macro": ppl_macro, "n_target_tokens": total_tok}


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    samples: list[dict],
    max_new_tokens: int,
    gen_batch_size: int = 16,
    nll_batch_size: int = 32,
    logger=None,
) -> dict:
    """Full part-1 evaluation: target ppl + greedy BLEU on a fixed sample set."""
    from ..utils import corpus_bleu, tokenize_words

    model.eval()
    prompts = [D.render_prompt(s["lang"], s["source"]) for s in samples]
    hyps_text = generate_batch(
        model, tokenizer, prompts, max_new_tokens, batch_size=gen_batch_size, logger=logger
    )
    refs = [s["target"] for s in samples]
    bleu = corpus_bleu(
        [tokenize_words(h) for h in hyps_text],
        [tokenize_words(r) for r in refs],
        max_n=4,
        smooth=True,
    )
    ppl = target_perplexity(model, tokenizer, samples, batch_size=nll_batch_size, logger=logger)
    if logger:
        logger.info("BLEU=%.3f", 100 * bleu)
    return {
        "bleu": bleu,
        "bleu_100": 100 * bleu,
        "ppl": ppl["ppl"],
        "ppl_macro": ppl["ppl_macro"],
        "n_samples": len(samples),
    }


@torch.no_grad()
def collect_expert_usage(
    model,
    tokenizer,
    samples: list[dict],
    source_langs: tuple[str, ...] = D.SOURCE_LANGS,
    batch_size: int = 32,
) -> dict:
    """Per-layer, per-expert token counts, run separately per source language.

    The forward pass covers the full rendered sequence (source + target
    context); sequences are labeled by their source language. A token routed
    to two experts (top-2) is counted for both; shared experts count every
    token.
    """
    model.eval()
    device = _device(model)
    pad_id = tokenizer.token_to_id("<pad>")
    moe_layers = [m for m in model.modules() if isinstance(m, MoE)]
    n_experts = moe_layers[0].n_experts
    n_ctx = model.config.N_ctx

    usage: dict[str, list[list[int]]] = {}
    for lang in source_langs:
        for layer in moe_layers:
            layer.reset_usage()
        lang_samples = [s for s in samples if s["lang"] == lang]
        for i in range(0, len(lang_samples), batch_size):
            batch = lang_samples[i : i + batch_size]
            rendered = [D.render_pair(s["lang"], s["source"], s["target"]) for s in batch]
            enc = [tokenizer.encode(r).ids[:n_ctx] for r in rendered]
            Lmax = max(len(e) for e in enc)
            input_ids = torch.full((len(batch), Lmax), pad_id, dtype=torch.long)
            for j, e in enumerate(enc):
                input_ids[j, : len(e)] = torch.tensor(e, dtype=torch.long)
            input_ids = input_ids.to(device)
            # Padding must not enter the usage histogram: vi and ja have
            # different length distributions, so unequal pad fractions would
            # show up as language specialization that is not there.
            for layer in moe_layers:
                layer.set_token_mask(input_ids != pad_id)
            model(input_ids)
            for layer in moe_layers:
                layer.set_token_mask(None)
        rows = []
        for layer in moe_layers:
            c = layer.get_usage()
            rows.append(c.float().tolist())
            layer.stop_usage()
        usage[lang] = rows
    return {
        "usage": {lang: torch.tensor(rows, dtype=torch.float32) for lang, rows in usage.items()},
        "n_experts": n_experts,
        "n_layers": len(moe_layers),
    }
