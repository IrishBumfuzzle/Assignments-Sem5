import json

import pytest

from src.part1 import baselines
from src.part1.baselines import fit_baselines, predict

LONG = "x" * 24 + "m" * 13 + "y" * 24
CORPUS = ["ab", "ab", "cd", "cd", "cd", "cb", "cb", "abc", LONG, LONG, "z" * 70]


@pytest.fixture(scope="module")
def fitted():
    return fit_baselines(iter(CORPUS))


def test_all_spaces(fitted):
    assert predict(fitted, "all_spaces", 0) == ""
    assert predict(fitted, "all_spaces", 7) == " " * 7


def test_position_majority_short(fitted):
    assert predict(fitted, "position_majority", 2) == "cb"
    assert predict(fitted, "position_majority", 3) == "abc"


def test_position_majority_long_uses_edges_and_middle(fitted):
    assert predict(fitted, "position_majority", 61) == LONG
    out = predict(fitted, "position_majority", 100)
    assert len(out) == 100
    assert out[:24] == "x" * 24
    assert out[-24:] == "y" * 24
    assert set(out[24:-24]) == {"m"}


def test_position_majority_unseen_short_length_falls_back_to_long_rule(fitted):
    assert predict(fitted, "position_majority", 5) == "xxxxx"
    assert predict(fitted, "position_majority", 0) == ""


def test_length_template_prefers_most_frequent_string(fitted):
    assert predict(fitted, "length_template", 2) == "cd"
    assert predict(fitted, "length_template", 3) == "abc"


def test_length_template_falls_back(fitted):
    assert predict(fitted, "length_template", 40) == predict(fitted, "position_majority", 40)
    assert predict(fitted, "length_template", 61) == LONG


def test_boundary_length_60_is_short():
    texts = ["a" * 60, "a" * 60, "b" * 61]
    f = fit_baselines(iter(texts))
    assert predict(f, "length_template", 60) == "a" * 60
    assert predict(f, "length_template", 61) == "b" * 61


def test_predict_lengths_match_request(fitted):
    for name in baselines.NAMES:
        for n in (0, 1, 2, 3, 30, 60, 61, 200):
            assert len(predict(fitted, name, n)) == n


def test_unknown_baseline_raises(fitted):
    with pytest.raises(ValueError):
        predict(fitted, "nope", 3)


def test_evaluate_scores_each_baseline(fitted):
    out = baselines.evaluate(fitted, ["cd", "abc", "  "])
    assert set(out) == set(baselines.NAMES)
    assert out["length_template"]["exact_match"] == pytest.approx(2 / 3)
    assert out["all_spaces"]["char_acc"] == pytest.approx(1 / 3)


def test_main_streams_files_and_writes_json(tmp_path, monkeypatch):
    for split, texts in {
        "train": CORPUS,
        "validation": ["cd", "ab"],
        "test": ["abc"],
    }.items():
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        (d / "cleaned.jsonl").write_text(
            "".join(json.dumps({"id": f"{split}:{i}", "text": t}) + "\n" for i, t in enumerate(texts))
        )
    monkeypatch.setattr(baselines, "DATA", tmp_path / "data")
    monkeypatch.setattr(baselines, "OUT", tmp_path / "results" / "baselines.json")
    baselines.main()
    result = json.loads((tmp_path / "results" / "baselines.json").read_text())
    assert set(result) == {"validation", "test"}
    assert set(result["validation"]) == set(baselines.NAMES)
    assert result["validation"]["length_template"]["exact_match"] == pytest.approx(0.5)
    assert result["test"]["length_template"]["exact_match"] == 1.0
