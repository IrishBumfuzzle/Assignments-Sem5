import json
import random
from itertools import zip_longest

import torch
from torch.utils.data import Dataset

PLAIN = " abcdefghijklmnopqrstuvwxyz"
BASE = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
FILLER = "!'+,-./:;<=>?[]_{}"
BASE_PAD = 63
TARGET_PAD = -100

_BASE_ID = {c: i for i, c in enumerate(BASE)}
_FILLER_ID = {c: i + 1 for i, c in enumerate(FILLER)}
_PLAIN_ID = {c: i for i, c in enumerate(PLAIN)}


def parse_cipher(s):
    b_ids, q_ids = [], []
    for ch in s:
        if ch in _BASE_ID:
            b_ids.append(_BASE_ID[ch])
            q_ids.append(0)
        elif ch in _FILLER_ID and q_ids and q_ids[-1] == 0:
            q_ids[-1] = _FILLER_ID[ch]
    return b_ids, q_ids


def encode_plain(s):
    return [_PLAIN_ID[c] for c in s]


def decode_plain(ids):
    return "".join(PLAIN[i] for i in ids)


def _stream_pairs(cipher_path, cleaned_path):
    with open(cipher_path, encoding="utf-8") as fc:
        if cleaned_path is None:
            for line in fc:
                row = json.loads(line)
                yield {"id": row["id"], "cipher": row["ciphertext"], "text": None}
            return
        with open(cleaned_path, encoding="utf-8") as ft:
            for lc, lt in zip_longest(fc, ft):
                assert lc is not None and lt is not None, "cipher and cleaned files differ in length"
                rc, rt = json.loads(lc), json.loads(lt)
                assert rc["id"] == rt["id"], f"id mismatch: {rc['id']} vs {rt['id']}"
                yield {"id": rc["id"], "cipher": rc["ciphertext"], "text": rt["text"]}


def read_jsonl_pairs(cipher_path, cleaned_path=None, limit=None, seed=None):
    stream = _stream_pairs(cipher_path, cleaned_path)
    if limit is None:
        return list(stream)
    if seed is None:
        rows = []
        for row in stream:
            if len(rows) >= limit:
                break
            rows.append(row)
        return rows
    rng = random.Random(seed)
    reservoir = []
    for i, row in enumerate(stream):
        if i < limit:
            reservoir.append(row)
        else:
            j = rng.randint(0, i)
            if j < limit:
                reservoir[j] = row
    return reservoir


class CipherDataset(Dataset):
    def __init__(self, rows, max_len, crop):
        assert crop in ("random", "head")
        self.rows = rows
        self.max_len = max_len
        self.crop = crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        b_ids, q_ids = parse_cipher(row["cipher"])
        length = len(b_ids)
        if row["text"] is None:
            y_ids = [TARGET_PAD] * length
        else:
            y_ids = encode_plain(row["text"])
        start, end = 0, length
        if self.max_len is not None and length > self.max_len:
            if self.crop == "random":
                start = random.randint(0, length - self.max_len)
            end = start + self.max_len
        return {
            "b": torch.tensor(b_ids[start:end], dtype=torch.long),
            "q": torch.tensor(q_ids[start:end], dtype=torch.long),
            "pos": torch.arange(start, end, dtype=torch.long),
            "y": torch.tensor(y_ids[start:end], dtype=torch.long),
            "length": length,
        }


def collate(items):
    n = torch.tensor([it["b"].numel() for it in items], dtype=torch.long)
    batch = {
        "b": torch.nn.utils.rnn.pad_sequence([it["b"] for it in items], batch_first=True, padding_value=BASE_PAD),
        "q": torch.nn.utils.rnn.pad_sequence([it["q"] for it in items], batch_first=True, padding_value=0),
        "pos": torch.nn.utils.rnn.pad_sequence([it["pos"] for it in items], batch_first=True, padding_value=0),
        "y": torch.nn.utils.rnn.pad_sequence([it["y"] for it in items], batch_first=True, padding_value=TARGET_PAD),
        "length": torch.tensor([it["length"] for it in items], dtype=torch.long),
        "n": n,
    }
    return batch


def length_batches(lengths, max_tokens, shuffle, seed):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, current = [], []
    for i in order:
        if current and (len(current) + 1) * lengths[i] > max_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches
