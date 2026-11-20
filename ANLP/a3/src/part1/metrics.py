from bisect import bisect_right
from collections import Counter

from rapidfuzz.distance import Levenshtein

from src.part1.data import PLAIN


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def compute_metrics(preds, golds):
    assert len(preds) == len(golds)
    n = max(len(golds), 1)
    char_acc = word_acc = lev = lev_norm = exact = 0.0
    w_tp = w_pred = w_gold = 0
    c_tp, c_pred, c_gold = Counter(), Counter(), Counter()
    for pred, gold in zip(preds, golds):
        m = min(len(pred), len(gold))
        hits = sum(a == b for a, b in zip(pred, gold))
        char_acc += hits / max(len(gold), 1)
        pw, gw = pred.split(), gold.split()
        word_acc += sum(a == b for a, b in zip(pw, gw)) / max(len(pw), len(gw), 1)
        pc, gc = Counter(pw), Counter(gw)
        w_tp += sum((pc & gc).values())
        w_pred += len(pw)
        w_gold += len(gw)
        for a, b in zip(pred[:m], gold[:m]):
            c_pred[a] += 1
            c_gold[b] += 1
            if a == b:
                c_tp[a] += 1
        d = Levenshtein.distance(pred, gold)
        lev += d
        lev_norm += d / max(len(gold), 1)
        exact += pred == gold
    wp, wr, wf = _prf(w_tp, w_pred, w_gold)
    scores = [_prf(c_tp[c], c_pred[c], c_gold[c]) for c in PLAIN if c_pred[c] or c_gold[c]]
    k = max(len(scores), 1)
    return {
        "char_acc": char_acc / n,
        "word_acc": word_acc / n,
        "word_precision": wp,
        "word_recall": wr,
        "word_f1": wf,
        "char_precision": sum(s[0] for s in scores) / k,
        "char_recall": sum(s[1] for s in scores) / k,
        "char_f1": sum(s[2] for s in scores) / k,
        "levenshtein": lev / n,
        "levenshtein_norm": lev_norm / n,
        "exact_match": exact / n,
    }


def position_accuracy(preds, golds, start, edges):
    bounds = [0, *edges]
    labels = [f"{lo}-{hi}" for lo, hi in zip(bounds, bounds[1:])]
    hits, count = [0] * len(labels), [0] * len(labels)
    for pred, gold in zip(preds, golds):
        for i in range(start, min(len(pred), len(gold), start + bounds[-1])):
            b = bisect_right(bounds, i - start) - 1
            count[b] += 1
            hits[b] += pred[i] == gold[i]
    return {
        label: {"hits": h, "count": c, "acc": h / c if c else None}
        for label, h, c in zip(labels, hits, count)
    }
