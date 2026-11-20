import random

from src.part1.data import BASE, FILLER, PLAIN

K = 8
CRIB = "zqxjkvwy"
FILLER_RATE = 0.131
MAX_CHARS = 1024


def encrypt(text, key, rng):
    out = []
    for i, ch in enumerate(text):
        out.append(BASE[(PLAIN.index(ch) + key[i % K]) % 63])
        if rng.random() < FILLER_RATE:
            out.append(rng.choice(FILLER))
    return "".join(out)


def s0_key():
    rng = random.Random(1234)
    return [rng.randrange(63) for _ in range(K)]


def make_rows(rows, task, seed):
    assert task in ("s0", "s1")
    rng = random.Random(seed)
    global_key = s0_key()
    out = []
    for row in rows:
        if task == "s0":
            text, key = row["text"][:MAX_CHARS], global_key
        else:
            text = (CRIB + row["text"])[:MAX_CHARS]
            key = [rng.randrange(63) for _ in range(K)]
        out.append({"id": row["id"], "cipher": encrypt(text, key, rng), "text": text})
    return out
