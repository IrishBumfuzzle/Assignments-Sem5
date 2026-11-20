"""Decoding strategies for part 3, built strictly on model.forward().

All functions take a batch (B, L) of already-encoded prompts (left-padded)
and return (B,) lists of generated token ids (EOS excluded). They use the
model's KV cache via `past_key_values` for efficiency, but only through
`model(...)` calls -- model.generate() is never used (assignment rule 3).

- greedy_decode:  argmax at every step.
- top_k_sample:   keep the k highest logit tokens, renormalize, sample.
- top_p_sample:   nucleus sampling (Holtzman et al. 2019, HF convention:
                  sort descending, accumulate probabilities, keep the
                  smallest prefix with cumulative probability > p -- the
                  boundary token is kept).
- beam_decode:    classic beam search over log-probabilities with optional
                  length penalty score = logP * L^(-alpha). With
                  beam_width=1, temperature 1 and length_penalty=0 it is
                  exactly greedy.

`min_length` masks EOS for the first `min_length` generated tokens (avoids
trivially empty stories in sampling); 0 by default.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F


def _mask_eos(logits: torch.Tensor, eos_id: int, mask: bool) -> torch.Tensor:
    if mask:
        logits = logits.clone()
        logits[:, eos_id] = float("-inf")
    return logits


def _prompt_mask(input_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    return (input_ids != pad_id).long()


@torch.no_grad()
def _sample_loop(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    pick_next,
    min_length: int = 0,
    eos_id: int | None = None,
) -> list[list[int]]:
    """Shared batched loop for greedy / top-k / top-p (no beam reordering)."""
    if eos_id is None:
        eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    B = input_ids.size(0)
    mask = _prompt_mask(input_ids, pad_id)
    out = model(input_ids, attention_mask=mask, use_cache=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :]

    done = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
    gen: list[list[int]] = [[] for _ in range(B)]
    for t in range(max_new_tokens):
        if done.all():
            break
        next_tok = pick_next(logits, t)  # (B,)
        for j in range(B):
            if not done[j]:
                gen[j].append(int(next_tok[j]))
        done |= next_tok == eos_id
        # Mask must cover the FULL kv length after this step: prompt (L) +
        # the t tokens already cached + this one (t+1). transformers v5
        # right-pads a short 2D mask with 0s (invalid), so a mask that is
        # one short would mask out the new token's own key position.
        full_mask = torch.cat([mask, torch.ones(B, t + 1, dtype=mask.dtype, device=mask.device)], dim=1)
        out = model(next_tok.unsqueeze(1), attention_mask=full_mask,
                    past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
    return gen


# ---------------------------------------------------------------------------
# Greedy
# ---------------------------------------------------------------------------


def greedy_decode(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    min_length: int = 0,
) -> list[list[int]]:
    def pick(logits, t):
        logits = _mask_eos(logits / temperature, tokenizer.eos_token_id, t < min_length)
        return logits.argmax(dim=-1)

    return _sample_loop(model, tokenizer, input_ids, max_new_tokens, pick, min_length)


# ---------------------------------------------------------------------------
# Top-k sampling
# ---------------------------------------------------------------------------


def top_k_sample(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    k: int,
    temperature: float = 1.0,
    min_length: int = 0,
) -> list[list[int]]:
    V = tokenizer.vocab_size

    def pick(logits, t):
        logits = _mask_eos(logits / temperature, tokenizer.eos_token_id, t < min_length)
        kk = min(k, V)
        v, i = torch.topk(logits, kk, dim=-1)
        sel = torch.full_like(logits, float("-inf"))
        sel.scatter_(-1, i, v)
        logp = sel - torch.logsumexp(sel, dim=-1, keepdim=True)
        return torch.multinomial(logp.exp(), 1).squeeze(-1)

    return _sample_loop(model, tokenizer, input_ids, max_new_tokens, pick, min_length)


# ---------------------------------------------------------------------------
# Top-p (nucleus) sampling
# ---------------------------------------------------------------------------


def top_p_sample(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    p: float,
    temperature: float = 1.0,
    min_length: int = 0,
) -> list[list[int]]:
    def pick(logits, t):
        logits = _mask_eos(logits / temperature, tokenizer.eos_token_id, t < min_length)
        sorted_v, sorted_i = torch.sort(logits, dim=-1, descending=True)
        sorted_p = torch.exp(sorted_v - torch.logsumexp(sorted_v, dim=-1, keepdim=True))
        cum = sorted_p.cumsum(dim=-1)
        # remove everything strictly beyond the nucleus; shift so the token
        # that crosses the threshold is kept (HF convention)
        remove = cum > p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        # `remove` is indexed by SORTED RANK, so it must be applied to
        # sorted_v (rank space) BEFORE scattering back to vocabulary order.
        # Applying it after the scatter masks vocab ids by rank index, which
        # keeps the lowest-numbered tokens instead of the nucleus.
        sorted_v = sorted_v.masked_fill(remove, float("-inf"))
        sel = torch.full_like(logits, float("-inf"))
        sel.scatter_(-1, sorted_i, sorted_v)
        logp = sel - torch.logsumexp(sel, dim=-1, keepdim=True)
        return torch.multinomial(logp.exp(), 1).squeeze(-1)

    return _sample_loop(model, tokenizer, input_ids, max_new_tokens, pick, min_length)


# ---------------------------------------------------------------------------
# Beam search
# ---------------------------------------------------------------------------


@torch.no_grad()
def beam_decode(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    beam_width: int,
    max_new_tokens: int,
    length_penalty: float = 0.0,
    min_length: int = 0,
) -> list[list[int]]:
    """Returns (B,) lists of token ids (EOS stripped).

    length_penalty: score = logP * L^(-alpha). 0 = no penalty.
    With beam_width=1 and length_penalty=0 this reproduces greedy exactly.
    """
    B, L = input_ids.shape
    W = beam_width
    device = input_ids.device
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    mask = _prompt_mask(input_ids, pad_id)

    out = model(input_ids, attention_mask=mask, use_cache=True)
    cache = out.past_key_values
    logp = F.log_softmax(out.logits[:, -1, :], dim=-1)  # (B, V)
    V = logp.size(-1)

    # -- initial expansion: top-W first tokens per row --------------------
    first = _mask_eos(logp, eos_id, 0 < min_length)
    topv, topi = torch.topk(first, W, dim=-1)  # (B, W)
    beams = torch.cat([input_ids.repeat_interleave(W, dim=0), topi.reshape(B * W, 1)], dim=1)
    accum = topv.reshape(B * W).contiguous()  # (B*W,)
    # A first token of EOS finishes that beam immediately (as greedy would).
    is_finished = topi.reshape(B * W) == eos_id
    # Expand the KV cache from B rows to B*W (one per beam) so the first
    # expansion step sees a cache matching the (B*W, 1) query batch.
    cache.reorder_cache(torch.arange(B, device=device).repeat_interleave(W))
    best_finished: list[tuple[float, torch.Tensor]] = [(-float("inf"), None)] * B

    def penalty(seq_len: torch.Tensor) -> torch.Tensor:
        if length_penalty == 0.0:
            return torch.ones_like(seq_len, dtype=torch.float32)
        return seq_len.float().pow(-length_penalty)

    # -- expansion steps ---------------------------------------------------
    for t in range(1, max_new_tokens):
        if is_finished.all():
            break
        full_mask = torch.cat(
            [mask.repeat_interleave(W, dim=0),
             torch.ones(B * W, t, dtype=mask.dtype, device=device)], dim=1)
        out = model(beams[:, -1:], attention_mask=full_mask,
                    past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        lp = F.log_softmax(out.logits[:, -1, :], dim=-1)
        lp = _mask_eos(lp, eos_id, t < min_length)

        cand = (accum.unsqueeze(-1) + lp).view(B, W, V)  # (B, W*V)
        # finished beams: frozen self-candidate (score unchanged, token=eos)
        fin = is_finished.view(B, W, 1)
        self_cand = torch.full_like(cand, float("-inf"))
        self_cand[:, :, eos_id] = accum.view(B, W)
        cand = torch.where(fin, self_cand, cand)

        topv, topi = torch.topk(cand.view(B, -1), W, dim=-1)  # (B, W)
        parents = topi // V                     # (B, W)
        toks = topi % V                         # (B, W)
        global_parent = (torch.arange(B, device=device).unsqueeze(1) * W
                         + parents).reshape(B * W)

        cache.reorder_cache(global_parent)
        beams = torch.cat([beams[global_parent], toks.reshape(B * W, 1)], dim=1)
        accum = topv.reshape(B * W).contiguous()
        is_finished = toks.reshape(B * W) == eos_id

        # record newly finished beams (best per row)
        lens = torch.full((B * W,), beams.size(1), device=device)
        for b in range(B):
            row_fin = is_finished[b * W : (b + 1) * W]
            if not row_fin.any():
                continue
            for w in torch.nonzero(row_fin).flatten().tolist():
                idx = b * W + w
                sc = float(accum[idx].item() * float(penalty(lens[idx]).item()))
                if sc > best_finished[b][0]:
                    seq = beams[idx].clone()
                    while seq.size(0) > L and int(seq[-1].item()) == eos_id:
                        seq = seq[:-1]
                    best_finished[b] = (sc, seq)

    # -- pick the best per row: finished vs still-open ---------------------
    results: list[list[int]] = []
    lens = torch.full((B * W,), beams.size(1), device=device)
    for b in range(B):
        best_sc, best_seq = best_finished[b]
        for w in range(W):
            idx = b * W + w
            sc = float(accum[idx].item() * float(penalty(lens[idx]).item()))
            if sc > best_sc:
                best_sc, best_seq = sc, beams[idx].clone()
        while best_seq.size(0) > L and int(best_seq[-1].item()) == eos_id:
            best_seq = best_seq[:-1]
        results.append(best_seq[L:].tolist())
    return results


# ---------------------------------------------------------------------------
# Timing (deliverable: decode time for beam widths 1/2/4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_decode_time(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    beam_width: int,
    max_new_tokens: int,
    n_warmup: int = 5,
    n_repeats: int = 3,
    batch_size: int = 16,
) -> dict:
    """Median/mean per-story decode time (seconds) for one beam width.

    Warms up on the first `n_warmup` prompts, then times `n_repeats` full
    passes over the same prompts (batches of `batch_size`).
    """
    model.eval()
    n = input_ids.size(0)

    def run_batch(chunk):
        return beam_decode(model, tokenizer, chunk, beam_width, max_new_tokens)

    # warmup: n_warmup prompts (rounded up to whole batches, at most n)
    n_warm = min(n, max(n_warmup, 1))
    for i in range(0, n_warm, batch_size):
        run_batch(input_ids[i : min(i + batch_size, n_warm)])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        for i in range(0, n, batch_size):
            run_batch(input_ids[i : i + batch_size])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    per_story = [t / n for t in times]
    import statistics

    return {
        "beam_width": beam_width,
        "n_prompts": n,
        "median_sec_per_story": statistics.median(per_story),
        "mean_sec_per_story": sum(per_story) / len(per_story),
        "total_sec_per_pass": sum(times) / len(times),
    }
