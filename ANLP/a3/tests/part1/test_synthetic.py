import random

from src.part1.data import BASE, FILLER, PLAIN, CipherDataset, parse_cipher
from src.part1.synthetic import CRIB, K, MAX_CHARS, encrypt, make_rows, s0_key

TEXTS = [
    "homarus gammarus known as the european lobster",
    "a quick brown fox jumps over the lazy dog " * 3,
    "x",
    "the end",
]


def make_source(texts=TEXTS):
    return [{"id": f"t:{i}", "cipher": "", "text": t} for i, t in enumerate(texts)]


def decrypt(cipher, key):
    b_ids, _ = parse_cipher(cipher)
    return "".join(PLAIN[(b - key[i % K]) % 63] for i, b in enumerate(b_ids))


def test_s0_round_trip():
    rows = make_rows(make_source(), "s0", seed=5)
    key = s0_key()
    for row in rows:
        assert decrypt(row["cipher"], key) == row["text"]


def test_round_trip_with_random_key():
    rng = random.Random(0)
    key = [rng.randrange(63) for _ in range(K)]
    text = "round trip with an arbitrary key"
    assert decrypt(encrypt(text, key, rng), key) == text


def test_filler_never_first_and_never_adjacent():
    long_text = "abcdefghij klmnopqrstuvwxyz " * 30
    rows = make_rows(make_source([long_text] * 5), "s0", seed=1)
    seen = 0
    for row in rows:
        cipher = row["cipher"]
        assert cipher[0] in BASE
        for a, b in zip(cipher, cipher[1:]):
            assert not (a in FILLER and b in FILLER)
        seen += sum(c in FILLER for c in cipher)
    assert seen > 0


def test_parse_length_equals_text_length():
    for task in ("s0", "s1"):
        for row in make_rows(make_source(), task, seed=3):
            b_ids, q_ids = parse_cipher(row["cipher"])
            assert len(b_ids) == len(q_ids) == len(row["text"])


def test_s1_rows_start_with_crib():
    for row in make_rows(make_source(), "s1", seed=2):
        assert row["text"].startswith(CRIB)
    assert make_rows(make_source(["abc"]), "s1", seed=2)[0]["text"] == CRIB + "abc"


def test_s1_fresh_key_per_row():
    rows = make_rows(make_source(["same text here"] * 4), "s1", seed=2)
    assert len({r["cipher"] for r in rows}) > 1


def test_s0_key_identical_across_seeds():
    a = make_rows(make_source(), "s0", seed=1)
    b = make_rows(make_source(), "s0", seed=99)
    key = s0_key()
    assert len(key) == K and all(0 <= k < 63 for k in key)
    for ra, rb in zip(a, b):
        assert decrypt(ra["cipher"], key) == decrypt(rb["cipher"], key) == ra["text"]


def test_truncation_to_max_chars():
    long_text = "abcdefghij " * 200
    for task in ("s0", "s1"):
        row = make_rows(make_source([long_text]), task, seed=0)[0]
        assert len(row["text"]) == MAX_CHARS
        assert len(parse_cipher(row["cipher"])[0]) == MAX_CHARS


def test_rows_feed_cipher_dataset():
    rows = make_rows(make_source(), "s1", seed=4)
    item = CipherDataset(rows, max_len=None, crop="head")[0]
    assert item["length"] == len(rows[0]["text"])
    assert item["y"].numel() == item["length"]


def test_make_rows_deterministic():
    assert make_rows(make_source(), "s1", seed=7) == make_rows(make_source(), "s1", seed=7)
    assert make_rows(make_source(), "s1", seed=7) != make_rows(make_source(), "s1", seed=8)
