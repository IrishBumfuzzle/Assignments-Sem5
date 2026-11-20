import json
import random
from pathlib import Path

import pytest
import torch

from src.part1.data import (
    BASE,
    FILLER,
    PLAIN,
    CipherDataset,
    collate,
    decode_plain,
    encode_plain,
    length_batches,
    parse_cipher,
    read_jsonl_pairs,
)

VALIDATION_DIR = Path(__file__).resolve().parents[2] / "data" / "part1" / "validation"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def pair_files(tmp_path):
    n = 50
    cipher = [{"id": f"x:{i}", "ciphertext": "ab" + "c" * i} for i in range(n)]
    cleaned = [{"id": f"x:{i}", "text": "a" * (2 + i)} for i in range(n)]
    cp, tp = tmp_path / "cipher.jsonl", tmp_path / "cleaned.jsonl"
    write_jsonl(cp, cipher)
    write_jsonl(tp, cleaned)
    return cp, tp


def test_alphabet_constants():
    assert len(PLAIN) == 27 and PLAIN[0] == " "
    assert len(BASE) == 63 and BASE[0] == " "
    assert len(FILLER) == 18
    assert not set(BASE) & set(FILLER)


def test_parse_cipher_basic():
    assert parse_cipher("a!b") == ([BASE.index("a"), BASE.index("b")], [1, 0])
    assert parse_cipher(" 1}") == ([0, 2], [0, 18])


def test_parse_cipher_drops_leading_filler():
    assert parse_cipher("!!a") == ([BASE.index("a")], [0])


def test_parse_cipher_keeps_first_filler():
    assert parse_cipher("a+-b") == ([BASE.index("a"), BASE.index("b")], [FILLER.index("+") + 1, 0])


def test_parse_cipher_ignores_other_characters():
    assert parse_cipher("a\né#b") == ([BASE.index("a"), BASE.index("b")], [0, 0])
    assert parse_cipher("") == ([], [])


def test_plain_round_trip():
    s = "hello world zebra"
    ids = encode_plain(s)
    assert ids[5] == 0 and max(ids) < 27
    assert decode_plain(ids) == s


def test_read_pairs_full(pair_files):
    cp, tp = pair_files
    rows = read_jsonl_pairs(cp, tp)
    assert len(rows) == 50
    assert rows[3] == {"id": "x:3", "cipher": "abccc", "text": "aaaaa"}


def test_read_pairs_without_cleaned(pair_files):
    cp, _ = pair_files
    rows = read_jsonl_pairs(cp, None, limit=3)
    assert [r["text"] for r in rows] == [None] * 3
    assert [r["id"] for r in rows] == ["x:0", "x:1", "x:2"]


def test_read_pairs_limit_without_seed_is_head(pair_files):
    cp, tp = pair_files
    rows = read_jsonl_pairs(cp, tp, limit=7)
    assert [r["id"] for r in rows] == [f"x:{i}" for i in range(7)]


def test_read_pairs_reservoir(pair_files):
    cp, tp = pair_files
    a = read_jsonl_pairs(cp, tp, limit=10, seed=1)
    b = read_jsonl_pairs(cp, tp, limit=10, seed=1)
    c = read_jsonl_pairs(cp, tp, limit=10, seed=2)
    assert a == b
    assert [r["id"] for r in a] != [r["id"] for r in c]
    assert len({r["id"] for r in a}) == 10
    assert any(int(r["id"].split(":")[1]) >= 10 for r in a)
    assert len(read_jsonl_pairs(cp, tp, limit=100, seed=1)) == 50


def test_read_pairs_reservoir_is_roughly_uniform(pair_files):
    cp, tp = pair_files
    counts = [0] * 50
    for seed in range(300):
        for r in read_jsonl_pairs(cp, tp, limit=5, seed=seed):
            counts[int(r["id"].split(":")[1])] += 1
    assert min(counts) > 0
    assert max(counts) < 3 * (300 * 5 / 50)


def test_read_pairs_id_mismatch(tmp_path):
    cp, tp = tmp_path / "c.jsonl", tmp_path / "t.jsonl"
    write_jsonl(cp, [{"id": "a", "ciphertext": "x"}])
    write_jsonl(tp, [{"id": "b", "text": "x"}])
    with pytest.raises(AssertionError):
        read_jsonl_pairs(cp, tp)


def test_read_pairs_length_mismatch(tmp_path):
    cp, tp = tmp_path / "c.jsonl", tmp_path / "t.jsonl"
    write_jsonl(cp, [{"id": "a", "ciphertext": "x"}, {"id": "b", "ciphertext": "x"}])
    write_jsonl(tp, [{"id": "a", "text": "x"}])
    with pytest.raises(AssertionError):
        read_jsonl_pairs(cp, tp)


def make_row(n):
    return {"id": "r", "cipher": "ab!" * n, "text": "ca" * n}


def test_dataset_no_crop():
    ds = CipherDataset([make_row(5)], max_len=None, crop="random")
    item = ds[0]
    assert item["length"] == 10
    assert item["pos"].tolist() == list(range(10))
    assert item["b"].shape == item["q"].shape == item["y"].shape == (10,)
    assert item["b"].dtype == item["y"].dtype == torch.long
    assert item["q"].tolist()[:4] == [0, 1, 0, 1]


def test_dataset_head_crop():
    ds = CipherDataset([make_row(10)], max_len=6, crop="head")
    item = ds[0]
    assert item["length"] == 20
    assert item["pos"].tolist() == list(range(6))
    assert item["y"].tolist() == encode_plain("ca" * 10)[:6]


def test_dataset_random_crop_window():
    row = {"id": "r", "cipher": "".join(BASE[i % 63] for i in range(100)), "text": "".join(PLAIN[i % 27] for i in range(100))}
    ds = CipherDataset([row], max_len=16, crop="random")
    starts = set()
    for _ in range(60):
        item = ds[0]
        pos = item["pos"].tolist()
        assert len(pos) == 16 and item["length"] == 100
        assert pos == list(range(pos[0], pos[0] + 16))
        assert pos[-1] < 100
        assert item["b"].tolist() == [p % 63 for p in pos]
        assert item["y"].tolist() == [p % 27 for p in pos]
        starts.add(pos[0])
    assert len(starts) > 1


def test_dataset_short_row_not_cropped():
    item = CipherDataset([make_row(2)], max_len=100, crop="random")[0]
    assert item["b"].numel() == 4 and item["length"] == 4


def test_dataset_no_text_gives_ignore_targets():
    row = {"id": "r", "cipher": "ab!c", "text": None}
    item = CipherDataset([row], max_len=None, crop="head")[0]
    assert item["y"].tolist() == [-100, -100, -100]
    assert item["q"].tolist() == [0, 1, 0]


def test_collate_padding():
    ds = CipherDataset([make_row(2), make_row(5), make_row(3)], max_len=None, crop="head")
    batch = collate([ds[i] for i in range(3)])
    assert batch["b"].shape == batch["q"].shape == batch["pos"].shape == batch["y"].shape == (3, 10)
    assert batch["length"].tolist() == [4, 10, 6]
    assert batch["n"].tolist() == [4, 10, 6]
    assert (batch["b"][0, 4:] == 63).all()
    assert (batch["q"][0, 4:] == 0).all()
    assert (batch["pos"][0, 4:] == 0).all()
    assert (batch["y"][0, 4:] == -100).all()
    assert (batch["y"][0, :4] >= 0).all()


def test_collate_cropped_length_vs_n():
    ds = CipherDataset([make_row(10), make_row(1)], max_len=5, crop="head")
    batch = collate([ds[0], ds[1]])
    assert batch["length"].tolist() == [20, 2]
    assert batch["n"].tolist() == [5, 2]


def test_length_batches_budget_and_coverage():
    rng = random.Random(0)
    lengths = [rng.randint(1, 200) for _ in range(300)]
    batches = length_batches(lengths, max_tokens=1000, shuffle=True, seed=3)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(300))
    for b in batches:
        assert len(b) * max(lengths[i] for i in b) <= 1000


def test_length_batches_overlong_row_alone():
    lengths = [5, 5, 5000, 6]
    batches = length_batches(lengths, max_tokens=100, shuffle=False, seed=0)
    assert [2] in batches
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3]


def test_length_batches_groups_similar_lengths():
    lengths = [10] * 20 + [100] * 20
    batches = length_batches(lengths, max_tokens=400, shuffle=False, seed=0)
    for b in batches:
        assert len({lengths[i] for i in b}) == 1


def test_length_batches_shuffle_deterministic():
    lengths = list(range(1, 200))
    a = length_batches(lengths, 300, True, 1)
    b = length_batches(lengths, 300, True, 1)
    c = length_batches(lengths, 300, True, 2)
    d = length_batches(lengths, 300, False, 1)
    assert a == b and a != c
    assert sorted(map(tuple, a)) == sorted(map(tuple, d))


@pytest.mark.skipif(not VALIDATION_DIR.exists(), reason="validation data missing")
def test_real_validation_lengths_match():
    rows = read_jsonl_pairs(VALIDATION_DIR / "cipher.jsonl", VALIDATION_DIR / "cleaned.jsonl")
    assert len(rows) > 0
    for r in rows:
        assert len(parse_cipher(r["cipher"])[0]) == len(r["text"]), r["id"]
