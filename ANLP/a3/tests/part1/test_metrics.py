import pytest

from src.part1.metrics import compute_metrics, position_accuracy

KEYS = {
    "char_acc",
    "word_acc",
    "word_precision",
    "word_recall",
    "word_f1",
    "char_precision",
    "char_recall",
    "char_f1",
    "levenshtein",
    "levenshtein_norm",
    "exact_match",
}


def test_perfect_prediction():
    m = compute_metrics(["the cat sat"], ["the cat sat"])
    assert set(m) == KEYS
    for k in KEYS - {"levenshtein", "levenshtein_norm"}:
        assert m[k] == pytest.approx(1.0)
    assert m["levenshtein"] == 0
    assert m["levenshtein_norm"] == 0


def test_substitution():
    m = compute_metrics(["abc"], ["abd"])
    assert m["char_acc"] == pytest.approx(2 / 3)
    assert m["word_acc"] == 0
    assert m["word_precision"] == 0
    assert m["word_recall"] == 0
    assert m["word_f1"] == 0
    assert m["char_precision"] == pytest.approx(0.5)
    assert m["char_recall"] == pytest.approx(0.5)
    assert m["char_f1"] == pytest.approx(0.5)
    assert m["levenshtein"] == 1
    assert m["levenshtein_norm"] == pytest.approx(1 / 3)
    assert m["exact_match"] == 0


def test_char_macro_averaging():
    m = compute_metrics(["aab"], ["abb"])
    assert m["char_precision"] == pytest.approx(0.75)
    assert m["char_recall"] == pytest.approx(0.75)
    assert m["char_f1"] == pytest.approx(2 / 3)


def test_pred_shorter_than_gold():
    m = compute_metrics(["ab"], ["abcd"])
    assert m["char_acc"] == pytest.approx(0.5)
    assert m["char_precision"] == pytest.approx(1.0)
    assert m["char_recall"] == pytest.approx(1.0)
    assert m["levenshtein"] == 2
    assert m["levenshtein_norm"] == pytest.approx(0.5)
    assert m["exact_match"] == 0


def test_pred_longer_than_gold():
    m = compute_metrics(["abcd"], ["ab"])
    assert m["char_acc"] == pytest.approx(1.0)
    assert m["char_precision"] == pytest.approx(1.0)
    assert m["levenshtein"] == 2
    assert m["levenshtein_norm"] == pytest.approx(1.0)
    assert m["exact_match"] == 0


def test_both_empty():
    m = compute_metrics([""], [""])
    assert m["exact_match"] == 1
    assert m["levenshtein"] == 0
    assert m["levenshtein_norm"] == 0
    assert m["char_acc"] == 0
    assert m["word_acc"] == 0
    assert m["char_f1"] == 0
    assert m["word_f1"] == 0


def test_empty_gold_nonempty_pred():
    m = compute_metrics(["a"], [""])
    assert m["char_acc"] == 0
    assert m["levenshtein"] == 1
    assert m["levenshtein_norm"] == pytest.approx(1.0)
    assert m["word_precision"] == 0
    assert m["word_recall"] == 0


def test_nonempty_gold_empty_pred():
    m = compute_metrics([""], ["ab cd"])
    assert m["char_acc"] == 0
    assert m["word_acc"] == 0
    assert m["levenshtein"] == 5
    assert m["levenshtein_norm"] == pytest.approx(1.0)
    assert m["char_precision"] == 0
    assert m["char_recall"] == 0


def test_word_positional_vs_bag():
    m = compute_metrics(["a b"], ["b a"])
    assert m["word_acc"] == 0
    assert m["word_precision"] == pytest.approx(1.0)
    assert m["word_recall"] == pytest.approx(1.0)
    assert m["word_f1"] == pytest.approx(1.0)


def test_word_acc_divides_by_longer_side():
    m = compute_metrics(["the cat"], ["the cat sat down"])
    assert m["word_acc"] == pytest.approx(0.5)
    assert m["word_precision"] == pytest.approx(1.0)
    assert m["word_recall"] == pytest.approx(0.5)
    assert m["word_f1"] == pytest.approx(2 / 3)


def test_word_multiset_counts():
    m = compute_metrics(["a a a"], ["a b"])
    assert m["word_precision"] == pytest.approx(1 / 3)
    assert m["word_recall"] == pytest.approx(1 / 2)


def test_word_micro_average_over_corpus():
    m = compute_metrics(["a b", "d"], ["a c", "d e f"])
    assert m["word_precision"] == pytest.approx(2 / 3)
    assert m["word_recall"] == pytest.approx(0.4)
    assert m["word_f1"] == pytest.approx(0.5)


def test_row_averaging():
    m = compute_metrics(["abcd", "xy"], ["abcd", "xz"])
    assert m["char_acc"] == pytest.approx(0.75)
    assert m["exact_match"] == pytest.approx(0.5)
    assert m["levenshtein"] == pytest.approx(0.5)
    assert m["levenshtein_norm"] == pytest.approx(0.25)


def test_spaces_are_a_plain_class():
    m = compute_metrics(["a b"], ["a b"])
    assert m["char_precision"] == pytest.approx(1.0)
    assert m["char_recall"] == pytest.approx(1.0)


def test_empty_corpus():
    m = compute_metrics([], [])
    assert set(m) == KEYS
    assert all(v == 0 for v in m.values())


def test_position_accuracy_bins_on_distance_from_start():
    golds = ["abcdefghijklmnop"]
    preds = ["abcdefghXXXXXXXX"]
    acc = position_accuracy(preds, golds, 2, (4, 8))
    assert list(acc) == ["0-4", "4-8"]
    assert acc["0-4"] == {"hits": 4, "count": 4, "acc": 1.0}
    assert acc["4-8"] == {"hits": 2, "count": 4, "acc": 0.5}


def test_position_accuracy_ignores_positions_before_start_and_beyond_last_edge():
    acc = position_accuracy(["xbcd", "abcd"], ["abcd", "abXd"], 1, (2,))
    assert acc["0-2"] == {"hits": 3, "count": 4, "acc": 0.75}


def test_position_accuracy_aligns_to_shorter_and_reports_empty_bins():
    acc = position_accuracy(["abc"], ["abcdef"], 0, (2, 4))
    assert acc["0-2"]["count"] == 2 and acc["2-4"] == {"hits": 1, "count": 1, "acc": 1.0}
    empty = position_accuracy([], [], 0, (2, 4))
    assert empty["0-2"] == {"hits": 0, "count": 0, "acc": None}


def test_position_accuracy_default_edges_label_the_curve():
    text = "a" * 1100
    acc = position_accuracy([text], [text], 8, (8, 16, 32, 64, 128, 256, 512, 1024))
    assert acc["512-1024"]["count"] == 512
    assert sum(b["count"] for b in acc.values()) == 1024
