"""Shared utilities: config loading, logging setup, timing, tokenization, BLEU."""

from __future__ import annotations

import logging
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply ``dotted.key=value`` overrides to a nested config dict (last wins)."""
    for item in overrides or []:
        key, _, raw = item.partition("=")
        assert _, f"override must be key=value, got {item!r}"
        value = _parse_scalar(raw)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = value
    return cfg


def _parse_scalar(raw: str):
    raw = raw.strip()
    try:
        import json

        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def setup_logger(name: str, out_dir: str | Path | None = None, level=logging.INFO) -> logging.Logger:
    """One console logger; if out_dir is given, also mirror to out_dir/train.log."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(out_dir / "train.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


@contextmanager
def timed(logger: logging.Logger, what: str):
    t0 = time.perf_counter()
    yield
    logger.info("%s: %.1fs", what, time.perf_counter() - t0)


class Timer:
    """Wall-clock timer for training loops (start/stop, total)."""

    def __init__(self):
        self._t0 = time.perf_counter()
        self.total = 0.0

    def elapsed(self) -> float:
        return self.total + (time.perf_counter() - self._t0)

    def reset(self):
        self._t0 = time.perf_counter()
        self.total = 0.0


@contextmanager
def file_lock(path: str | Path):
    """Advisory exclusive lock (flock) — serializes concurrent processes that
    build the same on-disk shared asset (tokenizer / token bank). Callers
    must re-check the asset's existence inside the lock (double-checked).
    No-op safety on platforms without flock (falls back to no locking)."""
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(path, "w")
    except OSError:
        yield
        return
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    except OSError:  # flock unavailable
        yield
    finally:
        try:
            fcntl.flock(f, fcntl.LOCK_UN)
        except OSError:
            pass
        f.close()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Text / token helpers (used by all three parts; plain whitespace tokenization)
# ---------------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)


def tokenize_words(text: str, lowercase: bool = True) -> list[str]:
    """Whitespace tokenization with light punctuation stripping.

    This is the tokenizer used for the *word-level* metrics (token overlap
    P/R/F1, first-sentence accuracy in part 3, and word-based BLEU). It is
    deliberately simple and fully defined so the metric is reproducible:
    lowercase -> strip punctuation (keep letters/digits/whitespace/apostrophe)
    -> split on whitespace.
    """
    if lowercase:
        text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    return text.split()


def normalize_text(text: str) -> str:
    """Normalize for display/comparison: strip, collapse whitespace."""
    return re.sub(r"\s+", " ", text.strip())


# ---------------------------------------------------------------------------
# BLEU (word-level, single reference) -- standard corpus BLEU implementation
# (NIST style): modified precision with clipping, geometric mean over n-grams,
# brevity penalty, optional add-1 smoothing. No external data dependencies
# (no nltk/punkt download needed).
# ---------------------------------------------------------------------------


def sentence_bleu_tokens(hypothesis: list[str], reference: list[str],
                         max_n: int = 4, smooth: bool = False) -> float:
    """BLEU of one hypothesis against one reference (returns 0..1)."""
    precisions = []
    total_h = len(hypothesis)
    total_r = len(reference)
    for n in range(1, max_n + 1):
        h_ngrams = _ngram_counts(hypothesis, n)
        r_ngrams = _ngram_counts(reference, n)
        matches = sum(min(c, r_ngrams.get(k, 0)) for k, c in h_ngrams.items())
        denom = max(sum(h_ngrams.values()), 1)
        if matches == 0:
            if smooth:
                p = 1.0 / denom  # add-1 smoothing (NIST "smooth"): (0+1)/(count+1)
            else:
                p = 0.0
        else:
            p = matches / denom
        precisions.append(p)
        if p == 0.0:
            break
    if any(p == 0.0 for p in precisions):
        return 0.0
    # geometric mean
    log_avg = sum(np.log(p) for p in precisions) / len(precisions)
    import math

    bp = 1.0 if total_h > total_r else math.exp(1 - total_r / max(total_h, 1))
    return float(bp * math.exp(log_avg))


def _ngram_counts(tokens: list[str], n: int) -> dict[tuple, int]:
    counts: dict[tuple, int] = {}
    for i in range(len(tokens) - n + 1):
        g = tuple(tokens[i : i + n])
        counts[g] = counts.get(g, 0) + 1
    return counts


def corpus_bleu(hypotheses: list[list[str]], references: list[list[str]],
                max_n: int = 4, smooth: bool = True) -> float:
    """Standard (NIST) corpus BLEU: n-gram counts accumulated over the corpus.

    Returns a score in [0, 1]. ``smooth=True`` uses add-1 smoothing of
    modified precisions (avoids 0 BLEU when any order of n-gram has no
    matches across the whole corpus).
    """
    assert len(hypotheses) == len(references)
    precisions = []
    total_h = total_r = 0
    for n in range(1, max_n + 1):
        h_counts: dict[tuple, int] = {}
        r_counts: dict[tuple, int] = {}
        for h, r in zip(hypotheses, references):
            total_h += len(h)
            total_r += len(r)
            for k, c in _ngram_counts(h, n).items():
                h_counts[k] = h_counts.get(k, 0) + c
            for k, c in _ngram_counts(r, n).items():
                r_counts[k] = r_counts.get(k, 0) + c
        matches = sum(min(c, r_counts.get(k, 0)) for k, c in h_counts.items())
        denom = max(sum(h_counts.values()), 1)
        if matches == 0:
            p = 1.0 / denom if smooth else 0.0
        else:
            p = matches / denom
        precisions.append(p)
    if any(p == 0.0 for p in precisions):
        return 0.0
    log_avg = sum(np.log(p) for p in precisions) / len(precisions)
    import math

    bp = 1.0 if total_h > total_r else math.exp(1 - total_r / max(total_h, 1))
    return float(bp * math.exp(log_avg))


def bleu_score_scale(hyps: list[list[str]], refs: list[list[str]],
                     max_n: int = 4, smooth: bool = True) -> float:
    """Corpus BLEU on the 0..100 scale (as commonly reported)."""
    return 100.0 * corpus_bleu(hyps, refs, max_n=max_n, smooth=smooth)
