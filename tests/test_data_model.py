from dataclasses import replace

import pytest
import torch

from llm_tuning.data import BOS, EOS, IGNORE, ByteTokenizer, Corpus, tokenize_records
from llm_tuning.model import TinyDecoder, inject_lora, parameter_counts
from llm_tuning.training import evaluate


def test_utf8_round_trip():
    t = ByteTokenizer()
    text = "Hello, Jakarta. 中文 🌱"
    assert t.decode([BOS] + t.encode(text) + [EOS]) == text


def test_all_next_token_targets_counted_once():
    records = [{"text": "abcdefghijklm"}, {"text": "x"}]
    data = tokenize_records(records, 4)
    assert data.tokens == 13 + 1 + 1 + 1
    y = data.y[data.y != IGNORE].tolist()
    assert y == ByteTokenizer().encode("abcdefghijklm") + [EOS] + ByteTokenizer().encode("x") + [EOS]
    assert data.x[0, 0] == BOS
    assert data.x[4, 0] == BOS


def test_sft_masks_prompt_not_first_response():
    data = tokenize_records([{"prompt": "abcd", "response": "xy"}], 4)
    assert data.y[data.y != IGNORE].tolist() == ByteTokenizer().encode("xy") + [EOS]
    assert data.x[0, 0] == ByteTokenizer().encode("d")[0]


def test_duplicate_cross_split_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        Corpus({"train": [{"text": "A  report"}], "validation": [{"text": "a report"}], "test": [{"text": "other"}]})


def test_prompt_leak_even_with_different_answers_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        Corpus({"train": [{"prompt": "Q", "response": "A"}],
                "validation": [{"prompt": "Q", "response": "B"}], "test": [{"text": "other"}]})


@pytest.mark.parametrize("task", ["language", "instructions"])
def test_bundled_data_valid_and_nonempty(task):
    corpus = Corpus.load(task=task)
    assert len(corpus.splits["train"]) == 432
    assert len(corpus.digest) == 64


def test_causal_model_cannot_see_future(model_config):
    torch.manual_seed(7)
    model = TinyDecoder(model_config).eval()
    a = torch.randint(3, 259, (2, 12))
    b = a.clone()
    b[:, 7:] = torch.randint(3, 259, (2, 5))
    torch.testing.assert_close(model(a)[:, :7], model(b)[:, :7], rtol=0, atol=0)
    assert not torch.equal(model(a)[:, 7:], model(b)[:, 7:])


def test_eval_disables_attention_dropout(model_config):
    model = TinyDecoder(replace(model_config, dropout=0.7)).eval()
    x = torch.ones((1, 8), dtype=torch.long)
    torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)


def test_lora_initially_preserves_function_and_freezes_base(model_config):
    model = TinyDecoder(model_config).eval()
    x = torch.randint(3, 259, (2, 8))
    expected = model(x).detach()
    inject_lora(model, rank=2, alpha=4)
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    trainable = [n for n,p in model.named_parameters() if p.requires_grad]
    assert all(n.endswith((".A", ".B")) for n in trainable)
    assert parameter_counts(model)["trainable"] < parameter_counts(model)["total"]
    with pytest.raises(ValueError, match="already"):
        inject_lora(model)


def test_evaluation_is_token_weighted_and_batch_invariant(corpus, model_config):
    model = TinyDecoder(model_config)
    blocks = tokenize_records(corpus.splits["validation"], 16)
    a, b = evaluate(model, blocks, batch_size=1), evaluate(model, blocks, batch_size=8)
    assert a["target_tokens"] == b["target_tokens"] == blocks.tokens
    assert a["nll"] == pytest.approx(b["nll"], abs=1e-6)
    assert model.training  # Evaluation restores mode.
