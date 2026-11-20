"""Data pipeline for part 1 (vi/ja -> en translation).

Dataset: belmind/en-vi-ja-curated-500k-triplets
  train 446,252 / validation 24,792 / test 24,792; fields: en, vi, ja.

Sequence format (one sequence per (source-language, triplet) pair):
    "<vi> {vi_text} <en> {en_text}"
    "<ja> {ja_text} <en> {en_text}"
The language tag lets a single model handle both directions; the target
region (for NLL / evaluation) is everything after the "<en>" tag token.

Tokenization: a single BPE trained on the train split (all three languages)
with the `tokenizers` library (byte-level, GPT2-style), saved to disk.

Encoded data is stored in a compact on-disk "token bank" (mmap'able .npz):
    ids_flat  int32[N_tokens]   concatenated token ids (no padding)
    offsets   int64[N_seq+1]    per-sequence start offsets
    langs     int8[N_seq]       0 = vi, 1 = ja
which keeps RAM usage low (the whole train bank is ~250 MB on disk) and makes
random access O(1) for the DataLoader workers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

DATASET_ID = "belumind/en-vi-ja-curated-500k-triplets"
SOURCE_LANGS = ("vi", "ja")
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<vi>", "<ja>"]
LANG_INDEX = {lang: i for i, lang in enumerate(SOURCE_LANGS)}


def render_pair(lang: str, src: str, tgt: str) -> str:
    return f"<{lang}> {src} <en> {tgt}"


def render_prompt(lang: str, src: str) -> str:
    # No trailing space: in training (render_pair) the space before the target
    # is merged into the first target word ("ĠHello"); a trailing space here
    # becomes a lone "Ġ" token the model almost never saw after <en>.
    return f"<{lang}> {src} <en>"


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def _text_iter(ds, max_rows: int | None, chunk: int = 4000):
    """Yield big chunks of joined text (one yield per `chunk` rows) so the
    Python->Rust iterator boundary is crossed ~1000 times instead of ~1.5M."""
    n = len(ds) if max_rows is None else min(max_rows, len(ds))
    buf = []
    for i in range(n):
        row = ds[i]
        buf.extend([row["en"], row["vi"], row["ja"]])
        if len(buf) >= chunk:
            yield "\n".join(buf)
            buf = []
    if buf:
        yield "\n".join(buf)


def build_tokenizer(
    vocab_size: int = 32768,
    out_path: str | Path | None = None,
    max_rows: int | None = None,
    logger=None,
) -> "Tokenizer":
    """Train a byte-level BPE on the train split (en+vi+ja) and return it.

    `max_rows` subsamples the train split (used for fast smoke tests).
    """
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if logger:
        logger.info("loading %s (train) for tokenizer training...", DATASET_ID)
    ds = load_dataset(DATASET_ID, split="train")
    if max_rows:
        ds = ds.select(range(min(max_rows, len(ds))))

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    # A ByteLevel pre-tokenizer MUST be paired with a ByteLevel decoder:
    # without it decode() just space-joins tokens and leaves the 'G-dot'
    # space markers in place, so generated text can never n-gram-match a
    # reference (BLEU 0.02 vs 1.47 on the same checkpoint).
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
    )
    if logger:
        logger.info("training BPE (vocab=%d, rows=%d)...", vocab_size, len(ds))
    tok.train_from_iterator(_text_iter(ds, None), trainer=trainer)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.mkdir(parents=True, exist_ok=True)  # out_path is the directory
        tok.save(str(out_path / "tokenizer.json"))
    return tok


def load_tokenizer(path: str | Path):
    from tokenizers import Tokenizer, decoders

    tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    # Set here too so tokenizers saved before the decoder was added still
    # decode correctly -- no need to retrain the BPE.
    tok.decoder = decoders.ByteLevel()
    return tok


# ---------------------------------------------------------------------------
# Token bank
# ---------------------------------------------------------------------------


def build_token_bank(
    tokenizer,
    split: str,
    out_path: str | Path,
    source_langs: tuple[str, ...] = SOURCE_LANGS,
    max_rows: int | None = None,
    logger=None,
) -> dict:
    """Render + encode one split into an on-disk token bank. Returns stats.

    `max_rows` subsamples the split (first N rows, file order) for smoke
    tests; the full runs leave it None.
    """
    from datasets import load_dataset

    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(DATASET_ID, split=split)
    if max_rows:
        ds = ds.select(range(min(max_rows, len(ds))))

    ids_chunks: list[np.ndarray] = []
    offsets = np.zeros(len(ds) * len(source_langs) + 1, dtype=np.int64)
    langs = np.zeros(len(ds) * len(source_langs), dtype=np.int8)
    total = 0
    dropped = 0
    n_seq = 0
    encode_chunk = 50_000

    for start in range(0, len(ds), encode_chunk):
        # NB: in datasets>=5 a slice ds[a:b] returns a dict of column lists;
        # select() keeps row dicts, which is what we iterate below.
        rows = ds.select(range(start, min(start + encode_chunk, len(ds))))
        texts = []
        lang_list = []
        for row in rows:
            for lang in source_langs:
                texts.append(render_pair(lang, row[lang], row["en"]))
                lang_list.append(LANG_INDEX[lang])
        enc = [e.ids for e in tokenizer.encode_batch(texts)]  # list[list[int]]
        arr = np.concatenate([np.asarray(e, dtype=np.int32) for e in enc])
        ids_chunks.append(arr)
        # NB: cumsum restarts at 0 for each chunk, so it must be shifted by the
        # running total (offsets[n_seq]) or every chunk after the first aliases
        # back into the start of ids_flat.
        offsets[n_seq + 1 : n_seq + 1 + len(enc)] = (
            offsets[n_seq] + np.cumsum([len(e) for e in enc])
        )
        langs[n_seq : n_seq + len(enc)] = np.asarray(lang_list, dtype=np.int8)
        n_seq += len(enc)

    offsets = offsets[: n_seq + 1]
    ids_flat = np.concatenate(ids_chunks) if ids_chunks else np.zeros(0, dtype=np.int32)
    # (sequences longer than N_ctx are truncated at load time, not dropped here;
    #  the dataset caps each side at ~100 tokens so with N_ctx=512 nothing is lost)
    np.savez(
        out_path / "bank.npz",
        ids_flat=ids_flat,
        offsets=offsets,
        langs=langs,
    )
    stats = {
        "n_sequences": int(n_seq),
        "total_tokens": int(ids_flat.shape[0]),
        "mean_len": float(ids_flat.shape[0] / max(n_seq, 1)),
        "dropped": dropped,
    }
    if logger:
        logger.info("bank[%s]: %s", split, stats)
    return stats


class TokenBank:
    """mmap'ed view over a bank.npz file."""

    def __init__(self, path: str | Path):
        self.arrays = np.load(Path(path) / "bank.npz", mmap_mode="r")
        self.ids_flat = self.arrays["ids_flat"]
        self.offsets = self.arrays["offsets"]
        self.langs = self.arrays["langs"]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def sequence(self, idx: int) -> np.ndarray:
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        return np.asarray(self.ids_flat[s:e], dtype=np.int32)


# ---------------------------------------------------------------------------
# Sequence packing
# ---------------------------------------------------------------------------


def build_packed_blocks(
    bank: "TokenBank",
    n_ctx: int,
    eos_id: int,
    seed: int = 1337,
    max_sequences: int | None = None,
) -> np.ndarray:
    """Concatenate every sequence, each terminated by <eos>, into one flat
    stream and cut it into dense (n_blocks, n_ctx) blocks.

    Two reasons this exists:

    1. Padding. Mean sequence length is 40.1 tokens; against N_ctx=256 the
       per-sequence loader spends 84% of every forward/backward on <pad>
       positions that contribute nothing (at N_ctx=512 it was 92%). Packed
       blocks are 100% real tokens, so the same wall-clock trains on ~6x more
       data.

    2. Termination. render_pair() emits "<lang> src <en> tgt" with no end
       marker, and the padded loader masks pad positions to -100, so a model
       trained that way never sees <eos> and never learns to stop -- greedy
       decoding then runs to max_new_tokens and repeats itself. Here every pair
       is followed by a real, predicted <eos>.

    Order is shuffled once from `seed`. All five FFN variants must see
    identical data in an identical order, so this is seeded from the run seed
    and never re-shuffled per variant.
    """
    n = len(bank) if max_sequences is None else min(max_sequences, len(bank))
    order = np.random.default_rng(seed).permutation(n)

    # One pre-sized buffer rather than concatenating ~2n small arrays.
    lengths = np.asarray(bank.offsets[1:] - bank.offsets[:-1])[:n]
    total = int(lengths.sum()) + n  # + one <eos> per sequence
    stream = np.empty(total, dtype=np.int32)
    pos = 0
    for i in order:
        seq = bank.sequence(int(i))
        stream[pos : pos + seq.shape[0]] = seq
        pos += seq.shape[0]
        stream[pos] = eos_id
        pos += 1

    n_blocks = pos // n_ctx
    return stream[: n_blocks * n_ctx].reshape(n_blocks, n_ctx)


class PackedDataset(Dataset):
    """Dense packed blocks. Every position is a real token, so labels are the
    input ids themselves and there is no -100 masking."""

    def __init__(self, blocks: np.ndarray):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i: int):
        ids = torch.from_numpy(self.blocks[i].astype(np.int64))
        return ids, ids.clone(), torch.tensor(ids.numel(), dtype=torch.long)


# ---------------------------------------------------------------------------
# Dataloader
# ---------------------------------------------------------------------------


class BankDataset(Dataset):
    def __init__(self, bank: TokenBank, n_ctx: int, pad_id: int, index: np.ndarray | None = None):
        self.bank = bank
        self.n_ctx = n_ctx
        self.pad_id = pad_id
        self.index = index if index is not None else np.arange(len(bank))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        idx = int(self.index[i])
        ids = self.bank.sequence(idx)
        ids = ids[: self.n_ctx]  # truncate (essentially a no-op at N_ctx=512)
        L = len(ids)
        input_ids = torch.full((self.n_ctx,), self.pad_id, dtype=torch.long)
        labels = torch.full((self.n_ctx,), -100, dtype=torch.long)
        if L:
            input_ids[:L] = torch.from_numpy(ids)
            labels[:L] = torch.from_numpy(ids)
        return input_ids, labels, torch.tensor(L, dtype=torch.long)


def make_dataloader(
    bank_path: str | Path,
    n_ctx: int,
    batch_size: int,
    pad_id: int,
    shuffle: bool = True,
    seed: int = 1337,
    max_samples: int | None = None,
    num_workers: int = 2,
    pack: bool = False,
    eos_id: int | None = None,
) -> DataLoader:
    bank = TokenBank(bank_path)
    if pack:
        assert eos_id is not None, "pack=True needs eos_id"
        ds = PackedDataset(build_packed_blocks(bank, n_ctx, eos_id, seed=seed,
                                               max_sequences=max_samples))
    else:
        if max_samples is not None:
            index = np.arange(min(max_samples, len(bank)))  # first N, file order
        else:
            index = None
        ds = BankDataset(bank, n_ctx, pad_id, index)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen if shuffle else None,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


# ---------------------------------------------------------------------------
# Fixed evaluation samples (first N triplets of the split, file order --
# deterministic across variants and runs)
# ---------------------------------------------------------------------------


def save_eval_samples(
    split: str,
    out_path: str | Path,
    max_samples: int = 2000,
    source_langs: tuple[str, ...] = SOURCE_LANGS,
) -> int:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split=split)
    n = min(max_samples, len(ds))
    samples = []
    for i in range(n):
        row = ds[i]
        for lang in source_langs:
            samples.append({"lang": lang, "source": row[lang], "target": row["en"]})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(samples, ensure_ascii=False))
    return len(samples)


def load_eval_samples(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())
