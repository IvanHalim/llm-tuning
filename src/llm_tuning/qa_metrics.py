"""Offline SQuAD 1.1 answer scores and response-token accounting."""
from __future__ import annotations

from collections import Counter
import math
import re
import string

_DELETE_PUNCTUATION = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Match the v1.1 evaluator's order, ASCII punctuation set and lowercase rule."""
    clean = text.lower().translate(_DELETE_PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", clean).split())


def score(prediction: str, answers: list[str]) -> dict:
    """Score one complete continuation against all references, in percentage points."""
    if not isinstance(prediction, str):
        raise ValueError("An answer must be text, including an empty string for an empty decode")
    if (not isinstance(answers, (list, tuple)) or not answers
            or not all(isinstance(answer, str) for answer in answers)):
        raise ValueError("SQuAD 1.1 requires a nonempty list of reference strings")
    text = normalize_answer(prediction)
    predicted = Counter(text.split())
    em = f1 = 0.0
    for answer in answers:
        reference = normalize_answer(answer)
        if text == reference:
            em = 100.0
        expected = Counter(reference.split())
        common = (predicted & expected).total()
        # In 1.1, even two empty normalized strings have zero token overlap.
        if common:
            f1 = max(f1, 200.0 * common / (predicted.total() + expected.total()))
    return {"em": em, "f1": f1}


def _rescore(records, expected_ids=None):
    """Reject partial/mixed runs and ignore any cached metrics in the input."""
    by_id = {}
    for row in records:
        key = row["id"]
        if not key or key in by_id:
            raise ValueError(f"Missing or duplicate QA ID {key!r}")
        for field in ("target_tokens", "input_tokens"):
            if type(row[field]) is not int or row[field] <= 0:
                raise ValueError(f"Invalid {field} for {key}")
        if not math.isfinite(row["nll_sum"]) or row["nll_sum"] < 0:
            raise ValueError(f"Invalid response loss for {key}")
        by_id[key] = {**row, **score(row["prediction"], row["answers"])}
    if not by_id or len({row["checkpoint"] for row in by_id.values()}) != 1:
        raise ValueError("Provide the complete set of generations from one checkpoint")
    if expected_ids is not None:
        expected = list(expected_ids)
        if len(expected) != len(by_id) or set(expected) != by_id.keys():
            raise ValueError("Generation IDs differ from the declared evaluation subset")
    return by_id


def _aggregate(rows):
    count = len(rows)
    tokens = sum(r["target_tokens"] for r in rows)
    nll = math.fsum(r["nll_sum"] for r in rows) / tokens if count else None
    return {
        "count": count,
        "em": math.fsum(r["em"] for r in rows) / count if count else None,
        "f1": math.fsum(r["f1"] for r in rows) / count if count else None,
        "target_tokens": tokens,
        "nll": nll,
        "perplexity": math.exp(nll) if count and nll < 700 else None,
    }


def summarize(records, *, expected_ids=None) -> dict:
    """Recompute metrics on raw continuations. Pass frozen IDs to verify coverage."""
    rows = _rescore(records, expected_ids).values()
    # The single EOT target is part of NLL, but excluded from the answer length.
    slices = {
        "input_le_192": [r for r in rows if r["input_tokens"] <= 192],
        "input_gt_192": [r for r in rows if r["input_tokens"] > 192],
        "answer_le_3": [r for r in rows if r["target_tokens"] - 1 <= 3],
        "answer_gt_3": [r for r in rows if r["target_tokens"] - 1 > 3],
    }
    return {
        **_aggregate(rows),
        "articles": len({r["title"] for r in rows}),
        "contexts": len({r["context_id"] for r in rows}),
        "empty_outputs": sum(not r["prediction"].strip() for r in rows),
        "terminations": dict(Counter(r["termination"] for r in rows)),
        "slices": {label: _aggregate(group) for label, group in slices.items()},
    }


def paired(base_records, full_records, lora_records) -> dict:
    """Align by ID, verify reference and token denominators, and subtract on matched rows."""
    base = _rescore(base_records)
    full = _rescore(full_records, base)
    lora = _rescore(lora_records, base)
    for key in base:
        for field in ("title", "context_id", "answers", "input_tokens", "target_tokens"):
            if not base[key][field] == full[key][field] == lora[key][field]:
                raise ValueError(f"Unmatched {field} for {key}")

    def difference(left, right):
        a, b = _aggregate(left.values()), _aggregate(right.values())
        changes = [left[k]["f1"] - right[k]["f1"] for k in base]
        return {
            "count": len(changes),
            "em": a["em"] - b["em"],
            "f1": a["f1"] - b["f1"],
            "nll": a["nll"] - b["nll"],
            "f1_wins": sum(delta > 0 for delta in changes),
            "f1_ties": changes.count(0),
            "f1_losses": sum(delta < 0 for delta in changes),
        }

    return {
        "full_minus_base": difference(full, base),
        "lora_minus_base": difference(lora, base),
        "full_minus_lora": difference(full, lora),
    }
