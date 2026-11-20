"""Part 3 orchestration: ROCStories prompts, all decoding strategies,
metrics (token-overlap P/R/F1, first-sentence accuracy, perplexities),
beam decoding-time measurements, and result/sample outputs.

Dataset: hamishivi/ROCStories (test split). Each row provides
  prompt        = first sentence of the story
  continuation  = sentences 2-5 (the reference continuation)
The first `n_samples` rows (file order, deterministic) are used.

Metric definitions (all word-level; tokenizer = lowercase + strip
punctuation + whitespace split, see src/utils.py::tokenize_words):
  token overlap: per story, multiset intersection I of generated and
    reference word tokens; P = |I|/|gen|, R = |I|/|ref|, F1 harmonic mean;
    macro-averaged over stories.
  token_accuracy: per-story Jaccard I / |gen u ref|, macro-averaged (the
    "accuracy" reported alongside P/R/F1).
  first-sentence agreement with the FIRST reference sentence (story
    sentence 2), see first_sentence_accuracy():
      first_sentence_coverage  mean LCS(gen, sent) / |sent|
      first_sentence_acc@0.3   fraction of stories with coverage >= 0.3
                               (cut chosen on 200 test stories; a choice)
      first_sentence_exact     whole sentence present as an in-order
                               subsequence (strict; ~0 for every strategy)
  reference perplexity: exp(mean per-token NLL of `continuation` given
    `prompt`) -- computed once (strategy-independent).
  self perplexity: same quantity computed on each strategy's own output.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import torch

from ..utils import setup_logger, tokenize_words
from . import decoding

DATASET_ID = "hamishivi/ROCStories"
MODEL_ID = "EleutherAI/pythia-160m"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_rocstories(n_samples: int, split: str = "test", logger=None) -> list[dict]:
    from datasets import load_dataset

    if logger:
        logger.info("loading %s (%s)...", DATASET_ID, split)
    ds = load_dataset(DATASET_ID, split=split)
    n = min(n_samples, len(ds))
    return [
        {"id": i, "prompt": ds[i]["prompt"], "reference": ds[i]["continuation"],
         "full_text": ds[i]["text"]}
        for i in range(n)
    ]


def load_model_and_tokenizer(model_id: str = MODEL_ID, device: str = "cuda", logger=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if logger:
        logger.info("loading %s on %s (cast to fp32)...", model_id, device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Pythia-160M ships fp16 weights, but its SDPA kernels round differently
    # for the (1 x L) cached query vs the full-sequence forward, which shifts
    # fp16 logits by up to ~0.5 and can flip argmax. The model is tiny, so we
    # run fp32 for exact, reproducible decoding (worst |Δlogp| ~2e-3 vs the
    # cache-free reference over 12 steps).
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).float()
    model.eval()
    return model, tokenizer


def encode_prompts(tokenizer, prompts: list[str], device: str) -> torch.Tensor:
    """Left-padded prompt batch."""
    enc = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    Lmax = max(len(e) for e in enc)
    pad = tokenizer.pad_token_id
    out = torch.full((len(enc), Lmax), pad, dtype=torch.long)
    for j, e in enumerate(enc):
        out[j, Lmax - len(e):] = torch.tensor(e, dtype=torch.long)
    return out.to(device)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _multiset_overlap(a: list[str], b: list[str]) -> int:
    return sum((Counter(a) & Counter(b)).values())


def token_overlap_metrics(hyps: list[str], refs: list[str]) -> dict:
    """Macro-averaged bag-of-tokens P / R / F1 / accuracy per story.

    Treating each story as a binary "is this word token produced?" decision over
    the vocabulary, with I = |gen n ref| as the multiset intersection:
        precision = I / |gen|      recall = I / |ref|
        accuracy  = I / |gen u ref|  (Jaccard)
    Accuracy is the set-prediction analogue of the usual TP/(TP+FP+FN): there is
    no true-negative term to count, since the negatives are the whole unused
    vocabulary. It is threshold-free and moves with the strategy, unlike an
    exact-match criterion, which is 0 for every strategy on open-ended text.
    """
    Ps, Rs, F1s, Accs = [], [], [], []
    for h, r in zip(hyps, refs):
        g, rf = tokenize_words(h), tokenize_words(r)
        inter = _multiset_overlap(g, rf)
        union = len(g) + len(rf) - inter
        p = inter / len(g) if g else 0.0
        rec = inter / len(rf) if rf else 0.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
        Ps.append(p)
        Rs.append(rec)
        F1s.append(f1)
        Accs.append(inter / union if union else 0.0)
    n = max(len(Ps), 1)
    return {"token_precision": sum(Ps) / n, "token_recall": sum(Rs) / n,
            "token_f1": sum(F1s) / n, "token_accuracy": sum(Accs) / n}


_FIRST_SENT_RE = re.compile(r"^(.*?[.!?])(?:\s|$)")


def _first_sentence(text: str) -> str:
    m = _FIRST_SENT_RE.match(text.strip())
    return m.group(1) if m else text


def _lcs_len(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence (O(|a|*|b|) time, O(|b|) space)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def first_sentence_accuracy(hyps: list[str], refs: list[str],
                            threshold: float = 0.3) -> dict:
    """Sentence-level agreement with the FIRST reference sentence (story
    sentence 2), reported three ways.

    The strict form -- every token of that sentence present, in order -- fires
    essentially never on free generation: it read 0.002 for all 11 strategies,
    and that 0.002 was only the two stories whose reference sentence tokenizes
    to nothing. It is kept as `first_sentence_exact` for continuity, but the
    graded LCS coverage is the number that separates the strategies:

        coverage   = LCS(gen, first_ref_sentence) / |first_ref_sentence|
        accuracy   = fraction of stories with coverage >= threshold

    LCS is the right primitive here because it is order-aware (unlike bag-of-
    tokens overlap) but tolerates the insertions a free continuation makes.
    Stories with an empty reference sentence are excluded rather than counted
    as hits, which is what inflated the old number.

    threshold=0.3 is chosen for discrimination, measured over 200 test stories
    (Pythia-160M, 96 new tokens) -- fraction of stories at or above each cut:

        cut    greedy  beam_w4  topk_50  topp_0.95
        0.3     0.135    0.080    0.375      0.270   <- spread 4.7x
        0.4     0.065    0.030    0.145      0.100
        0.5     0.030    0.010    0.055      0.035   <- all near zero again

    `first_sentence_coverage` (the mean of the ratio) is the threshold-free
    version of the same signal and orders the strategies identically; report
    both and the threshold, since the cut is a choice, not a given.
    """
    exact, hits, covs, scored = 0, 0, [], 0
    for h, r in zip(hyps, refs):
        target = tokenize_words(_first_sentence(r))
        gen = tokenize_words(h)
        if not target:
            continue
        scored += 1
        cov = _lcs_len(gen, target) / len(target)
        covs.append(cov)
        if cov >= threshold:
            hits += 1
        it = iter(gen)
        if all(any(t == x for x in it) for t in target):
            exact += 1
    d = max(scored, 1)
    return {"first_sentence_acc@0.3": hits / d, "first_sentence_coverage": sum(covs) / d,
            "first_sentence_exact": exact / d, "n_accuracy_scored": scored}


@torch.no_grad()
def perplexity(model, tokenizer, prompts: list[str], continuations: list[str],
               batch_size: int = 16, device: str = "cuda") -> dict:
    """Perplexity of `continuations` given `prompts`.

    Returns:
      perplexity        corpus ppl = exp(total NLL / total continuation tokens),
                        i.e. token-weighted (long stories count for more).
      perplexity_macro  story-weighted ppl = exp(mean over stories of each
                        story's mean NLL) -- the geometric mean of per-story
                        perplexity, NOT the arithmetic mean of exp(NLL).
      n_scored          stories that contributed.
      n_skipped_empty   stories dropped because the continuation was empty.
    """
    pad = tokenizer.pad_token_id
    total_nll, total_tok, per_sample, n_skipped = 0.0, 0, [], 0
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i : i + batch_size]
        bc = continuations[i : i + batch_size]
        ep = [tokenizer.encode(p, add_special_tokens=False) for p in bp]
        # Prompt and continuation are encoded separately, so restore the
        # word-boundary space BPE folds into the first continuation token
        # (" He", not "He"); without it the first token is scored as an
        # out-of-distribution glued-on word.
        bc = [c if (not c or c[0].isspace() or p[-1:].isspace()) else " " + c
              for p, c in zip(bp, bc)]
        ec = [tokenizer.encode(c, add_special_tokens=False) for c in bc]
        Lps = [len(e) for e in ep]
        Lcs = [len(e) for e in ec]
        Lmax = max(Lp + Lc for Lp, Lc in zip(Lps, Lcs))
        ids = torch.full((len(bp), Lmax), pad, dtype=torch.long)
        mask = torch.zeros((len(bp), Lmax), dtype=torch.long)
        for j in range(len(bp)):
            seq = ep[j] + ec[j]
            ids[j, Lmax - len(seq):] = torch.tensor(seq, dtype=torch.long)
            mask[j, Lmax - len(seq):] = 1
        ids, mask = ids.to(device), mask.to(device)
        out = model(ids, attention_mask=mask)
        logp = torch.log_softmax(out.logits, dim=-1)  # (B, L, V)
        # NLL of the continuation tokens: for row j, absolute token index
        # q in [Lmax - Lc_j, Lmax - Lc_j + Lc_j), nll at logp[q-1, token_q]
        B = len(bp)
        for j in range(B):
            Lc = Lcs[j]
            q0 = Lmax - Lc
            # A strategy can emit an empty continuation (top-p 0.8 does, and so
            # does an empty reference): Lc == 0 leaves nll empty and nll.mean()
            # is nan, which poisons the macro average. Skip those samples and
            # report how many were skipped.
            if Lc == 0 or q0 - 1 < 0:
                n_skipped += 1
                continue
            tok = ids[j, q0:]  # (Lc,)
            nll = -logp[j, q0 - 1: q0 - 1 + Lc, :].gather(-1, tok.view(-1, 1)).squeeze(-1)
            per_sample.append(float(nll.mean().item()))
            total_nll += float(nll.sum().item())
            total_tok += Lc
    ppl_corpus = float(torch.exp(torch.tensor(total_nll / max(total_tok, 1))).item())
    # Macro = geometric mean of per-story perplexity, i.e. exp of the mean of
    # per-story mean NLL. The arithmetic mean of exp(NLL) is not a usable
    # statistic here: exp is convex and the NLL distribution is heavy-tailed,
    # so a single degenerate story (NLL ~ 40) swamps the other 999 and the
    # average reports ~1e17 instead of ~13.
    ppl_macro = (float(torch.exp(torch.tensor(statistics.fmean(per_sample))).item())
                 if per_sample else float("nan"))
    return {"perplexity": ppl_corpus, "perplexity_macro": ppl_macro,
            "n_scored": len(per_sample), "n_skipped_empty": n_skipped}


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------


def run(cfg: dict, out_root: str | Path) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("part3", out_root)
    device = cfg.get("device", "cuda")
    n_samples = cfg["data"]["n_samples"]
    max_new_tokens = cfg["data"]["max_new_tokens"]
    batch_size = cfg["data"]["batch_size"]
    temperature = cfg["data"].get("temperature", 1.0)
    length_penalty = cfg["data"].get("length_penalty", 0.0)

    model, tokenizer = load_model_and_tokenizer(cfg["model"]["model_id"], device, logger)
    stories = load_rocstories(n_samples, logger=logger)
    logger.info("stories: %d", len(stories))

    prompts = [s["prompt"] for s in stories]
    refs = [s["reference"] for s in stories]

    # Encode all prompts (left-padded).
    all_ids = encode_prompts(tokenizer, prompts, device)

    strategies: dict[str, callable] = {
        "greedy": lambda x: decoding.greedy_decode(model, tokenizer, x, max_new_tokens,
                                                   temperature=temperature),
        **{f"beam_w{w}": (lambda x, w=w: decoding.beam_decode(
            model, tokenizer, x, w, max_new_tokens, length_penalty=length_penalty))
           for w in cfg["strategies"]["beam_widths"]},
        **{f"topk_{k}": (lambda x, k=k: decoding.top_k_sample(
            model, tokenizer, x, max_new_tokens, k=k, temperature=temperature))
           for k in cfg["strategies"]["topk_values"]},
        **{f"topp_{p}": (lambda x, p=p: decoding.top_p_sample(
            model, tokenizer, x, max_new_tokens, p=p, temperature=temperature))
           for p in cfg["strategies"]["topp_values"]},
    }

    results: dict[str, dict] = {}
    strategy_hyps: dict[str, list[str]] = {}
    raw_dir = out_root / "raw_generations"
    raw_dir.mkdir(parents=True, exist_ok=True)

    seed = cfg.get("seed", 0)
    for si, (name, fn) in enumerate(strategies.items()):
        jsonl_path = raw_dir / f"generations_{name}.jsonl"
        txt_path = raw_dir / f"generations_{name}.txt"

        hyps = None
        if jsonl_path.exists():
            try:
                cached_lines = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
                if len(cached_lines) == len(prompts):
                    hyps = [item["generation"] for item in cached_lines]
                    logger.info("reusing %d cached generations for %s", len(hyps), name)
            except Exception:
                hyps = None

        if hyps is None:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Per-strategy seed: sampled generations are reproducible and do
            # not depend on which strategies ran before.
            torch.manual_seed(seed + si)
            torch.cuda.manual_seed_all(seed + si)
            step_batch = 16 if "beam_w4" in name else batch_size
            hyp_ids: list[list[int]] = []
            for i in range(0, len(prompts), step_batch):
                chunk = all_ids[i : i + step_batch]
                hyp_ids.extend(fn(chunk))
            hyps = [tokenizer.decode(toks, skip_special_tokens=True).strip() for toks in hyp_ids]

            # Raw generations for all test stories (deliverable: raw generations from each decoding strategy)
            with open(jsonl_path, "w") as f:
                for s, h in zip(stories, hyps):
                    f.write(json.dumps({"id": s["id"], "prompt": s["prompt"], "reference": s["reference"], "generation": h}) + "\n")
            with open(txt_path, "w") as f:
                for s, h in zip(stories, hyps):
                    f.write(f"--- story {s['id']} ---\nPROMPT:     {s['prompt']}\nREFERENCE:  {s['reference']}\nGENERATED:  {h}\n\n")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        overlap = token_overlap_metrics(hyps, refs)
        acc = first_sentence_accuracy(hyps, refs)
        ppl = perplexity(model, tokenizer, prompts, hyps,
                         batch_size=16, device=device)

        strategy_hyps[name] = hyps
        row = {
            "strategy": name,
            **overlap,
            **acc,
            "self_perplexity": ppl["perplexity"],
            "self_perplexity_macro": ppl["perplexity_macro"],
            "n_empty_generations": ppl["n_skipped_empty"],
        }
        results[name] = row
        logger.info("%s: %s", name, {k: round(v, 4) for k, v in row.items() if k != "strategy"})

        # sample outputs (first `sample_k` stories)
        k = cfg["data"].get("sample_k", 20)
        with open(out_root / f"samples_{name}.txt", "w") as f:
            for s, h in zip(stories[:k], hyps[:k]):
                f.write(f"--- story {s['id']} ---\n")
                f.write(f"PROMPT:     {s['prompt']}\n")
                f.write(f"REFERENCE:  {s['reference']}\n")
                f.write(f"GENERATED:  {h}\n\n")

    # Deliverable check: beam width 1 with length_penalty=0 must reproduce
    # greedy decoding exactly.
    if "greedy" in strategy_hyps and "beam_w1" in strategy_hyps:
        g, b1 = strategy_hyps["greedy"], strategy_hyps["beam_w1"]
        assert len(g) == len(b1) and all(a == c for a, c in zip(g, b1)), (
            "beam_width=1 (length_penalty=0) did not reproduce greedy decoding"
        )
        logger.info("checked: beam_w1 == greedy (exact match on %d stories)", len(g))

    # reference perplexity (strategy-independent, computed once)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    ref_ppl = perplexity(model, tokenizer, prompts, refs, batch_size=16, device=device)
    logger.info("reference perplexity: corpus=%.3f macro=%.3f",
                ref_ppl["perplexity"], ref_ppl["perplexity_macro"])

    # beam timing (widths 1/2/4)
    n_time = cfg["timing"]["n_prompts"]
    warm = cfg["timing"]["warmup"]
    reps = cfg["timing"]["repeats"]
    timing = []
    timing_csv = out_root / "beam_timing.csv"
    if cfg["timing"].get("reuse_existing", False) and timing_csv.exists():
        # Timing is hardware-specific: keep the measurement from the GPU the
        # generations were produced on instead of re-timing elsewhere.
        timing = [{k: (float(v) if "." in v else int(v)) for k, v in r.items()}
                  for r in csv.DictReader(timing_csv.open())]
        logger.info("reusing beam timing from %s", timing_csv)
    for w in ([] if timing else cfg["timing"]["beam_widths"]):
        t = decoding.measure_decode_time(model, tokenizer, all_ids[:n_time], w,
                                         max_new_tokens, n_warmup=warm, n_repeats=reps)
        timing.append(t)
        logger.info("beam w=%d: %.3f s/story (median)", w, t["median_sec_per_story"])

    # write CSVs
    with open(out_root / "results.csv", "w", newline="") as f:
        keys = ["strategy", "token_precision", "token_recall", "token_f1",
                "token_accuracy", "first_sentence_acc@0.3", "first_sentence_coverage",
                "first_sentence_exact", "self_perplexity", "self_perplexity_macro"]
        wcsv = csv.DictWriter(f, fieldnames=keys)
        wcsv.writeheader()
        for row in results.values():
            wcsv.writerow({k: row[k] for k in keys})

    with open(out_root / "beam_timing.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=["beam_width", "n_prompts",
                                             "median_sec_per_story",
                                             "mean_sec_per_story",
                                             "total_sec_per_pass"])
        wcsv.writeheader()
        for t in timing:
            wcsv.writerow(t)

    summary = {
        "model": cfg["model"]["model_id"],
        "n_stories": len(stories),
        "max_new_tokens": max_new_tokens,
        "reference_perplexity": ref_ppl,
        "strategies": results,
        "beam_timing": timing,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("done: %s", out_root)
    return summary
