"""Offline mechanics with a small random Llama, never the measured checkpoint."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from llm_tuning import qa_engine as engine
from llm_tuning.utils import file_sha256

CFG = dict(device="cpu", threads=1, micro_batch=1, accumulation=2, updates=4,
           checkpoint_every=2, eval_batch=3, max_new_tokens=5, context_limit=32,
           seed=120, rank=2, alpha=4, dropout=0.0, target_modules=["q_proj", "v_proj"],
           weight_decay=0.01, clip=1.0)
ROWS = [
    {"id": "a", "prefix": [1, 7, 2, 4, 6], "target": [5, 8, 2]},
    {"id": "b", "prefix": [1, 8, 4], "target": [7, 2]},
    {"id": "c", "prefix": [1, 4, 6, 3], "target": [6, 3, 5, 2]},
]
TOKENIZER = SimpleNamespace(eos_token_id=2, pad_token_id=2,
                            decode=lambda tokens, **kw: " ".join(map(str, tokens)))


@pytest.fixture
def llama(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(456)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=16, max_position_embeddings=32, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        bos_token_id=1, eos_token_id=2, pad_token_id=2, tie_word_embeddings=True,
    ))
    model.save_pretrained(tmp_path / "llama")
    return tmp_path / "llama"


def test_shift_pad_equals_eos_and_full_prompt():
    x, y, mask = engine.training_batch(ROWS[:2], 2)
    assert x.tolist() == [[1, 7, 2, 4, 6, 5, 8], [1, 8, 4, 7, 2, 2, 2]]
    assert y.tolist() == [[-100] * 4 + [5, 8, 2], [-100] * 2 + [7, 2] + [-100] * 3]
    assert mask.tolist() == [[1] * 7, [1] * 4 + [0] * 3]
    for i, row in enumerate(ROWS[:2]):
        first = int((y[i] != -100).nonzero()[0].item())
        assert x[i, :first + 1].tolist() == row["prefix"]
    with pytest.raises(ValueError, match="1 QA examples with no supervised"):
        engine.training_batch([ROWS[0], dict(ROWS[1], target=[])], 2)
    with pytest.raises(ValueError, match="nonempty"):
        engine.training_batch([], 2)


def test_token_accumulation_matches_direct_causal_loss_and_gradients(llama):
    # Compare to a literal full projection, one batch, one manual shift.
    full = engine.load_model(CFG, llama, "full", training=True)
    x, y, mask = engine.training_batch(ROWS, 2)
    logits = full(input_ids=x, attention_mask=mask).logits
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(full.parameters(), 1.0)
    split = engine.load_model(CFG, llama, "full", training=True)
    optimizer = torch.optim.AdamW(split.parameters(), lr=0.0001)
    step = engine.update(split, optimizer, ROWS, micro_batch=1, clip=1.0)
    assert step["input_tokens"] == step["input_slots"] == 18
    assert step["target_tokens"] == 9
    assert step["nll"] == pytest.approx(loss.item(), rel=1e-6)
    assert step["grad_norm"] == pytest.approx(norm.item(), rel=1e-6)
    for a, b in zip(full.parameters(), split.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)
        assert optimizer.state[b]["step"].item() == 1


def test_lora_frozen_and_reload_matches_in_memory(llama, tmp_path):
    before = file_sha256(llama / "model.safetensors")
    model = engine.load_model(CFG, llama, "lora", training=True)
    frozen = {name: p.clone() for name, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    engine.update(model, optimizer, ROWS, 2, 1.0)
    for name, p in model.named_parameters():
        if name in frozen:
            assert p.grad is None and torch.equal(frozen[name], p)
        else:
            assert ".q_proj." in name or ".v_proj." in name
            if ".lora_B." in name:
                assert p.grad.norm() > 0
    model.eval()
    model.save_pretrained(tmp_path / "adapter", save_embedding_layers=False)
    with torch.inference_mode():
        outputs = engine._generate(model, TOKENIZER, ROWS, 5)
        totals = engine._losses(model, ROWS)[0].sum(dim=1).tolist()
    replay, _ = engine.evaluate(CFG, llama, TOKENIZER, ROWS, "lora", tmp_path / "adapter")
    assert outputs == [{k: row[k] for k in outputs[0]} for row in replay]
    assert [r["nll_sum"] for r in replay] == totals
    assert before == file_sha256(llama / "model.safetensors")
    with pytest.raises(ValueError, match="Missing linear"):
        engine.load_model(dict(CFG, target_modules=["q_proj", "nonexistent"]), llama, "lora")


def test_batch_greedy_matches_single_and_excludes_prefix(llama):
    batch, metrics = engine.evaluate(CFG, llama, TOKENIZER, ROWS, "base")
    single, _ = engine.evaluate(dict(CFG, eval_batch=1), llama, TOKENIZER, ROWS, "base")
    assert metrics["generated_tokens"] == sum(len(row["token_ids"]) for row in batch)
    for x, y in zip(batch, single, strict=True):
        assert x["nll_sum"] == pytest.approx(y["nll_sum"], rel=1e-6)
        assert x["token_ids"] == y["token_ids"]
        assert len(x["token_ids"]) <= 5
        assert x["prediction"] == y["prediction"]
    changed = [dict(row, target=[8, 5, 2]) for row in ROWS]
    altered, _ = engine.evaluate(CFG, llama, TOKENIZER, changed, "base")
    assert [r["token_ids"] for r in batch] == [r["token_ids"] for r in altered]
    with pytest.raises(ValueError, match="declared context"):
        engine.evaluate(dict(CFG, context_limit=9), llama, TOKENIZER, ROWS, "base")


def test_generation_retains_whitespace_and_stops_at_first_eos():
    def generate(input_ids, attention_mask, **kwargs):
        assert input_ids.tolist() == [[1, 7, 2, 4, 6], [2, 2, 1, 8, 4]]
        assert attention_mask.tolist() == [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]
        return torch.cat((input_ids, torch.tensor([[2, 2, 2], [5, 4, 3]])), dim=1)
    model = SimpleNamespace(device="cpu", generate=generate)
    tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=2,
                                decode=lambda tokens, **kw: " x " if tokens == [5, 4, 3] else "")
    assert engine._generate(model, tokenizer, ROWS[:2], 3) == [
        {"prediction": "", "token_ids": [2], "termination": "eos"},
        {"prediction": " x ", "token_ids": [5, 4, 3], "termination": "length"},
    ]


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_interrupted_updates_resume_exactly_and_reject_drift(llama, tmp_path, mode, monkeypatch):
    config = dict(CFG, dropout=0.3)
    before = file_sha256(llama / "model.safetensors")
    reference = engine.train(config, llama, ROWS, mode, 1e-3, tmp_path / "ref", "sig")
    out = tmp_path / "trial"
    count = 0
    update = engine.update

    def interrupt(*args):
        nonlocal count
        result = update(*args)
        count += 1
        if count == 3:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(engine, "update", interrupt)
    with pytest.raises(KeyboardInterrupt):
        engine.train(config, llama, ROWS, mode, 1e-3, out, "sig")
    recovery = out / "recovery.pt"
    assert recovery.exists() and not (out / "model").exists()
    state = torch.load(recovery, map_location="cpu", weights_only=True)
    assert len(state["history"]) == 2
    assert all(v["step"] == 2 for v in state["optimizer"]["state"].values())
    assert state["rng"]["cpu"].numel() and state["sampler"].numel()
    with pytest.raises(ValueError, match="Incompatible"):
        engine.train(config, llama, ROWS, mode, 1e-3, out, "changed")
    with pytest.raises(ValueError, match="Incompatible"):
        engine.train(config, llama, ROWS, mode, 1e-5, out, "sig")
    torch.rand(17)
    monkeypatch.setattr(engine, "update", update)
    result = engine.train(config, llama, ROWS, mode, 1e-3, out, "sig")
    assert result["resumed_at"] == 2 and result["examples"] == 8
    assert not recovery.exists()
    for key in ("input_tokens", "target_tokens", "input_slots", "updates", "trainable"):
        assert result[key] == reference[key]
    assert [h["nll"] for h in result["history"]] == [h["nll"] for h in reference["history"]]
    assert before == file_sha256(llama / "model.safetensors")
    expected = engine.load_model(config, llama, mode, tmp_path / "ref/model")
    resumed = engine.load_model(config, llama, mode, out / "model")
    for p, q in zip(expected.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(p, q)
