import json
from collections import Counter, defaultdict
from pathlib import Path

from src.part1.metrics import compute_metrics

SHORT = 60
EDGE = 24
DATA = Path("data/part1")
OUT = Path("results/part1/baselines.json")
NAMES = ("all_spaces", "position_majority", "length_template")


def _top(counter):
    return counter.most_common(1)[0][0] if counter else " "


def fit_baselines(texts_iter):
    short = defaultdict(lambda: defaultdict(Counter))
    start = defaultdict(Counter)
    end = defaultdict(Counter)
    middle = Counter()
    templates = defaultdict(Counter)
    for text in texts_iter:
        n = len(text)
        if n <= SHORT:
            for i, ch in enumerate(text):
                short[n][i][ch] += 1
            templates[n][text] += 1
            continue
        for i, ch in enumerate(text):
            if i < EDGE:
                start[i][ch] += 1
            elif n - 1 - i < EDGE:
                end[n - 1 - i][ch] += 1
            else:
                middle[ch] += 1
    return {
        "short": {n: [_top(c[i]) for i in range(n)] for n, c in short.items()},
        "start": [_top(start[i]) for i in range(EDGE)],
        "end": [_top(end[j]) for j in range(EDGE)],
        "middle": _top(middle),
        "templates": {n: _top(c) for n, c in templates.items()},
    }


def _position_majority(baselines, length):
    if length <= SHORT and length in baselines["short"]:
        return "".join(baselines["short"][length])
    chars = []
    for i in range(length):
        if i < EDGE:
            chars.append(baselines["start"][i])
        elif length - 1 - i < EDGE:
            chars.append(baselines["end"][length - 1 - i])
        else:
            chars.append(baselines["middle"])
    return "".join(chars)


def predict(baselines, name, length):
    if name == "all_spaces":
        return " " * length
    if name == "position_majority":
        return _position_majority(baselines, length)
    if name == "length_template":
        if length <= SHORT and length in baselines["templates"]:
            return baselines["templates"][length]
        return _position_majority(baselines, length)
    raise ValueError(name)


def _read_texts(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def evaluate(baselines, texts):
    return {
        name: compute_metrics([predict(baselines, name, len(t)) for t in texts], texts)
        for name in NAMES
    }


def main():
    baselines = fit_baselines(_read_texts(DATA / "train" / "cleaned.jsonl"))
    results = {
        split: evaluate(baselines, list(_read_texts(DATA / split / "cleaned.jsonl")))
        for split in ("validation", "test")
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
