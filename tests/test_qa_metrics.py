import json
import math

import pytest

from llm_tuning.qa_metrics import normalize_answer, paired, score, summarize


@pytest.mark.parametrize(("prediction", "answers", "em", "f1"), [
    (" An\nAPPLE!! ", ["pear", "The apple"], 100, 100),
    ("red red red", ["red blue", "red red"], 0, 80),
    ("land green", ["green land"], 0, 100),
    ("St. John's", ["st johns"], 100, 100),
    ("The city is Paris.", ["London", "Paris"], 0, 50),
    ("", ["Paris"], 0, 0),
    ("", ["The"], 100, 0),  # v1.1 zero-overlap convention
    ("Straße", ["STRASSE"], 0, 0),
    ("X—Y", ["XY"], 0, 0),
])
def test_squad_v11_examples(prediction, answers, em, f1):
    assert score(prediction, answers) == {"em": em, "f1": pytest.approx(f1)}


def test_normalization_order_and_missing_references():
    assert normalize_answer(" a-THE\tA 'cat' ate an apple...") == "athe cat ate apple"
    for answers in ([], "red", [None]):
        with pytest.raises(ValueError, match="reference"):
            score("red", answers)


def records():
    common = {"checkpoint": "base", "context_id": "q", "title": "title", "answers": ["red"],
              "em": -1, "f1": -1, "prompt": "red", "input_tokens": 192, "termination": "eos"}
    return [
        {**common, "id": "1", "prediction": "", "nll_sum": 2, "target_tokens": 2},
        {**common, "id": "2", "prediction": "red", "nll_sum": 8, "target_tokens": 4},
        {**common, "id": "3", "prediction": "red blue", "input_tokens": 193, "nll_sum": 12,
         "answers": ["bright red all day", "red"], "target_tokens": 6, "termination": "length"},
    ]


def test_replay_uses_complete_raw_predictions_and_token_denominators():
    rows = json.loads(json.dumps(records()))
    results = summarize(rows, expected_ids=["2", "1", "3"])
    assert results["count"] == 3
    assert results["em"] == pytest.approx(100 / 3)
    assert results["f1"] == pytest.approx((100 + 200 / 3) / 3)
    assert results["nll"] == 22 / 12
    assert results["perplexity"] == pytest.approx(math.exp(22 / 12))
    assert results["target_tokens"] == 12
    assert results["terminations"] == {"eos": 2, "length": 1}
    assert results["contexts"] == results["articles"] == results["empty_outputs"] == 1
    assert results["slices"]["input_le_192"]["nll"] == 10 / 6
    assert results["slices"]["input_gt_192"]["count"] == 1
    assert results["slices"]["answer_le_3"]["count"] == 2
    assert results["slices"]["answer_gt_3"]["target_tokens"] == 6
    assert summarize(rows[:1])["slices"]["answer_gt_3"]["em"] is None
    assert rows[0]["em"] == -1


@pytest.mark.parametrize("change", [
    {"target_tokens": 0}, {"input_tokens": 0}, {"nll_sum": float("nan")},
    {"nll_sum": -1}, {"id": "1"}, {"checkpoint": "other"}, {"prediction": None},
])
def test_corrupt_generation_rejected(change):
    rows = records()
    rows[-1].update(change)
    with pytest.raises(ValueError):
        summarize(rows)


def test_paired_comparison_aligns_ids_and_keeps_nll_token_weighting():
    base, full, lora = records(), records(), records()
    full[0].update(prediction="red", nll_sum=1)
    lora[1].update(prediction="blue", nll_sum=10)
    result = paired(base, full[::-1], lora)
    assert result["full_minus_base"]["em"] == pytest.approx(100 / 3)
    assert result["lora_minus_base"]["f1"] == pytest.approx(-100 / 3)
    diff = result["full_minus_lora"]
    assert diff["f1"] == pytest.approx(200 / 3)
    assert diff["nll"] == pytest.approx(-3 / 12)
    assert (diff["f1_wins"], diff["f1_losses"], diff["f1_ties"]) == (2, 0, 1)
    with pytest.raises(ValueError, match="IDs"):
        paired(base, full, lora[:-1])
    with pytest.raises(ValueError, match="IDs"):
        summarize(full, expected_ids=["1", "1", "3"])
    lora[0].update(answers=["blue"])
    with pytest.raises(ValueError, match="Unmatched answers"):
        paired(base, full, lora)
