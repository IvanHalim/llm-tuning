# Reading a SQuAD 1.1 result

Each question contributes one generated continuation. The decoder removes the padded prompt width and stops on the first end-of-turn token or the declared length limit. The saved token IDs include the stop token if produced. We decode all preceding tokens and keep every word, including explanations and copied passages. Length-limited answers and empty responses stay in the denominator. The termination counts make truncation visible even if a length-limited string happens to match.

## Two ways to be right

The [v1.1 evaluator](https://github.com/allenai/bi-att-flow/blob/498c8026d92a8bcf0286e2d216d092d444d02d76/squad/evaluate-v1.1.py) lowercases, deletes ASCII punctuation, removes whole words *a*, *an* and *the*, then collapses whitespace. It tests equality for exact match (EM). For F1 it counts normalized words with multiplicity. If the prediction and reference have lengths *p* and *r* and share *m* words, F1 in points is `200m / (p + r)`. Zero overlap gives zero F1, even when both normalized strings are empty. In that edge case EM is 100.

For example, “red red red” and “red red” have two shared words and a combined length of five. The scores are 0 EM and 80 F1. For each question take the maximum for each metric over **all** accepted references. The reported scores are means across questions on a 0–100 scale. Differences use percentage points.

## What the loss measures

Teacher forcing uses only the first reference in publisher order, plus the assistant end-of-turn target. Summing per-question negative log likelihoods and dividing by their total number of supervised tokens gives NLL in nats per token. Perplexity is `exp(NLL)` (null when NLL is at least 700). Compare losses only with the same tokenizer, template, targets and mask. A valid alternative answer can receive perfect EM and a high NLL on the first reference.

The [offline scorer](../src/llm_tuning/qa_metrics.py) recalculates EM and F1 from saved text and aggregates saved token losses. It ignores cached scores. Pass the declared ID list to `summarize(records, expected_ids=ids)` to check for missing, extra or duplicated questions. A fresh forward pass is required to independently remeasure loss. Diagnostic groups use input length (up to 192 prefix tokens or longer) and first-answer length (up to three model tokens or longer, excluding the stop token). Empty slices have zero support and null scores.

Paired comparisons verify the ID set, article, passage ID, reference order and token counts. Each difference subtracts the second arm from the first. F1 wins, ties and losses count questions. The NLL difference uses the common token denominator. Questions sharing passages can have correlated outcomes. No confidence intervals or independent-training-seed claims follow from these counts.

## Upstream parity

On 20 December 2026 we compared against the reviewed [Allen Institute mirror of the official script](https://raw.githubusercontent.com/allenai/bi-att-flow/498c8026d92a8bcf0286e2d216d092d444d02d76/squad/evaluate-v1.1.py). Its SHA-256 is `f5a673dbbd173e29e9ea38f1b2091d883583b77b3a4c17144b223fb0f2f9bd09`. Both mean scores agreed exactly over a Cartesian product of 13 strings (169 questions). Over 13 multi-reference examples the EM difference was zero and the absolute F1 difference was below 2 × 10⁻¹⁴ points. [Unit tests](../tests/test_qa_metrics.py) check individual cases and corrupt records.

The upstream script also matched both means exactly on the 40 saved validation generations of the unchanged SmolLM2 checkpoint. To repeat, explicitly fetch the script and run the optional checker. It refuses any other digest. Supply saved evaluation JSON files after the script path to check those too. The ordinary test suite and scoring commands need no download.

```bash
mkdir -p runs
curl -fsSL https://raw.githubusercontent.com/allenai/bi-att-flow/498c8026d92a8bcf0286e2d216d092d444d02d76/squad/evaluate-v1.1.py -o runs/evaluate-v1.1.py
python scripts/check_qa_scorer.py runs/evaluate-v1.1.py examples/qa/validation/base.json
```
