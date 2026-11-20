"""Data pipeline for part 2 (NTP pretraining on HAP-E).

Dataset: browndw/human-ai-parallel-corpus (single "train" split, 66,320 rows
of {doc_id, text}). doc_id encodes the parallel structure, 8,290 base docs:
    <base>@chunk_1                    human text, part 1 (the prompt)
    <base>@chunk_2                    human text, part 2 (the continuation)
    <base>@gpt-4o-2024-08-06          LLM continuation (one of six models;
    <base>@<other LLMs ...>           gpt-4o is the one we compare against)

Usage for this part:
- NTP training/eval documents: every row -- the human text (chunk_1 +
  chunk_2) plus each LLM continuation as its own document (`include_llm`,
  default true; false restricts to the human subset, ~1/4 of the tokens).
  95/5 train/eval split at the base-doc level (seeded).
- BLEU generation eval: first N eval docs; prompt = chunk_1, reference =
  chunk_2 (human), side comparison = gpt-4o continuation.
- Tokenizer: byte-level BPE (English) trained on all HAP-E text.
- TOKEN_BUDGET = total number of tokens in the train bank (computed here).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from ..utils import file_lock

DATASET_ID = "browndw/human-ai-parallel-corpus"
LLM_REF_MODEL = "gpt-4o-2024-08-06"
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def load_hape(max_docs: int | None = None, logger=None):
    """Return {base_id: {"chunk1": str, "chunk2": str, "llm": {model: str}}}.

    Rows for the same base document are joined; LLM rows are keyed by the
    part of the doc_id after '@'.
    """
    if logger:
        logger.info("loading %s ...", DATASET_ID)
    ds = load_dataset(DATASET_ID, split="train")
    docs: dict[str, dict] = {}
    for row in ds:
        doc_id, text = row["doc_id"], row["text"]
        base, _, part = doc_id.partition("@")
        d = docs.setdefault(base, {"chunk1": None, "chunk2": None, "llm": {}})
        if part == "chunk_1":
            d["chunk1"] = text
        elif part == "chunk_2":
            d["chunk2"] = text
        else:
            d["llm"][part] = text
    docs = {k: v for k, v in docs.items()
            if v["chunk1"] is not None and v["chunk2"] is not None}
    base_ids = sorted(docs.keys())
    if max_docs:
        base_ids = base_ids[:max_docs]
    return {b: docs[b] for b in base_ids}


def train_eval_split(docs: dict, eval_frac: float = 0.05, seed: int = 1337):
    """Doc-level split; eval = last `eval_frac` of a seeded permutation."""
    base_ids = sorted(docs.keys())
    perm = np.random.default_rng(seed).permutation(len(base_ids))
    n_eval = max(1, int(round(len(base_ids) * eval_frac)))
    eval_idx = set(perm[:n_eval].tolist())
    train = [b for i, b in enumerate(base_ids) if i not in eval_idx]
    eval_ = [b for i, b in enumerate(base_ids) if i in eval_idx]
    return train, eval_


def split_texts(docs: dict, ids: list[str], include_llm: bool = True) -> list[str]:
    """NTP documents for one split: the human text of each base doc
    (chunk_1 + chunk_2) and, with `include_llm`, every LLM continuation row
    as its own document -- i.e. every row of the corpus, so 1x the train
    bank is 1x the dataset. The split is by base doc, so the LLM rows of an
    eval doc never reach training."""
    texts = []
    for b in ids:
        texts.append(docs[b]["chunk1"] + " " + docs[b]["chunk2"])
        if include_llm:
            texts.extend(docs[b]["llm"][m] for m in sorted(docs[b]["llm"]))
    return texts


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def build_tokenizer(docs: dict, vocab_size: int = 32768,
                    out_path: str | Path | None = None, logger=None) -> Tokenizer:
    def text_iter(chunk=40):
        buf = []
        for d in docs.values():
            buf.append(d["chunk1"])
            buf.append(d["chunk2"])
            for t in d["llm"].values():
                buf.append(t)
            if len(buf) >= chunk:
                yield "\n".join(buf)
                buf = []
        if buf:
            yield "\n".join(buf)

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    # A ByteLevel pre-tokenizer MUST be paired with a ByteLevel decoder:
    # without it decode() just space-joins tokens and leaves the 'G-dot'
    # space markers in place, so generated text can never n-gram-match a
    # reference (BLEU 0.02 vs 1.47 on the same checkpoint).
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
                                  min_frequency=2)
    if logger:
        logger.info("training BPE on HAP-E (vocab=%d)...", vocab_size)
    tok.train_from_iterator(text_iter(), trainer=trainer)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.mkdir(parents=True, exist_ok=True)  # out_path is the directory
        tok.save(str(out_path / "tokenizer.json"))
    return tok


def load_tokenizer(path: str | Path) -> Tokenizer:
    tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    # Set here too so tokenizers saved before the decoder was added still
    # decode correctly -- no need to retrain the BPE.
    tok.decoder = decoders.ByteLevel()
    return tok


# ---------------------------------------------------------------------------
# Token banks + dense blocks
# ---------------------------------------------------------------------------


def write_bank(texts: list[str], tokenizer, out_dir: str | Path,
               doc_eos: bool = False) -> dict:
    """Encode texts into an on-disk bank (ids_flat, offsets, lengths).
    With `doc_eos`, every document ends in <eos>, so packed blocks mark
    document boundaries instead of running unrelated texts together."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = [e.ids for e in tokenizer.encode_batch(texts)]
    if doc_eos:
        eos = tokenizer.token_to_id("<eos>")
        enc = [e + [eos] for e in enc]
    lengths = np.asarray([len(e) for e in enc], dtype=np.int64)
    ids_flat = np.concatenate([np.asarray(e, dtype=np.int32) for e in enc])
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    # Write-then-rename: other array tasks test for bank.npz without the lock.
    tmp = out_dir / "bank.tmp.npz"
    np.savez(tmp, ids_flat=ids_flat, offsets=offsets, lengths=lengths)
    os.replace(tmp, out_dir / "bank.npz")
    return {"n_documents": len(texts), "total_tokens": int(ids_flat.shape[0])}


def read_bank(path: str | Path):
    a = np.load(Path(path) / "bank.npz", mmap_mode="r")
    return a


def make_dense_blocks(bank: dict, n_ctx: int, shuffle: bool, seed: int) -> np.ndarray:
    """Concatenate (optionally doc-shuffled) document tokens and cut into
    dense (N, n_ctx) blocks; the tail shorter than n_ctx is dropped."""
    ids_flat = bank["ids_flat"]
    offsets = bank["offsets"]
    n_docs = len(offsets) - 1
    order = np.arange(n_docs)
    if shuffle:
        order = np.random.default_rng(seed).permutation(n_docs)
    chunks = [np.asarray(ids_flat[int(offsets[i]) : int(offsets[i + 1])]) for i in order]
    full = np.concatenate(chunks)
    n_blocks = full.shape[0] // n_ctx
    return full[: n_blocks * n_ctx].reshape(n_blocks, n_ctx).astype(np.int32)


# ---------------------------------------------------------------------------
# Top-level build (cached on disk, shared by all optimizer runs)
# ---------------------------------------------------------------------------


def build_part2_data(cfg: dict, out_root, logger) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    # Concurrent optimizer runs share this directory; serialize the build
    # (later processes re-check existence inside the lock and skip).
    tok_path = out_root / "tokenizer"
    if (tok_path / "tokenizer.json").exists():
        logger.info("reusing cached tokenizer at %s", tok_path)
        tokenizer = load_tokenizer(tok_path)
    else:
        with file_lock(out_root / ".lock_tokenizer"):
            if (tok_path / "tokenizer.json").exists():
                tokenizer = load_tokenizer(tok_path)
            else:
                docs = load_hape(max_docs=cfg["data"].get("max_docs"), logger=logger)
                logger.info("HAP-E docs: %d", len(docs))
                tokenizer = build_tokenizer(
                    docs, vocab_size=cfg["data"]["tokenizer_vocab_size"],
                    out_path=tok_path, logger=logger)

    docs = load_hape(max_docs=cfg["data"].get("max_docs"), logger=logger)
    train_ids, eval_ids = train_eval_split(docs, eval_frac=cfg["data"]["eval_frac"], seed=seed)
    logger.info("split: train=%d eval=%d docs", len(train_ids), len(eval_ids))

    stats = {}
    for split, ids in (("train", train_ids), ("eval", eval_ids)):
        bank_dir = out_root / f"bank_{split}"
        if (bank_dir / "bank.npz").exists():
            logger.info("reusing cached bank[%s]", split)
        else:
            with file_lock(out_root / f".lock_bank_{split}"):
                if (bank_dir / "bank.npz").exists():
                    continue
                texts = split_texts(docs, ids, cfg["data"].get("include_llm", True))
                stats[split] = write_bank(texts, tokenizer, bank_dir,
                                          doc_eos=cfg["data"].get("doc_eos", False))
                logger.info("bank[%s]: %s", split, stats[split])

    # BLEU generation samples: first N eval docs (deterministic order)
    n_bleu = cfg["eval"]["bleu_samples"]
    samples = []
    for b in eval_ids[:n_bleu]:
        samples.append({
            "doc_id": b,
            "prompt": docs[b]["chunk1"],
            "reference": docs[b]["chunk2"],
            "llm_reference": docs[b]["llm"].get(LLM_REF_MODEL, ""),
        })
    (out_root / f"bleu_samples_{n_bleu}.json").write_text(json.dumps(samples, ensure_ascii=False))

    token_budget = int(read_bank(out_root / "bank_train")["lengths"].sum())
    return {
        "tokenizer": tokenizer,
        "banks": {"train": out_root / "bank_train", "eval": out_root / "bank_eval"},
        "bleu_samples": samples,
        "token_budget": int(token_budget),
        "llm_ref_model": LLM_REF_MODEL,
    }
