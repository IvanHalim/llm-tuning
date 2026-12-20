"""Offline protocol and CLI contract, with tiny locally initialized weights only."""
from copy import deepcopy
import io
import json
from pathlib import Path

import pytest

from llm_tuning import qa_protocol, qa_source, qa_study, qa_worker
from llm_tuning.cli import main
from llm_tuning.qa_protocol import manifest_at, read
from llm_tuning.utils import atomic_json, file_sha256, fingerprint

ROOT = Path(__file__).resolve().parents[1]
CONFIG = read(ROOT / "configs/qa-quick.json")


def test_select_f1_then_em_then_lower_nll_then_id():
    cfg = dict(CONFIG, confirmation_seeds=[73])
    scores = {t["trial_id"]: dict(f1=5, em=3, nll=4) for t in qa_study.candidates(cfg)}
    scores["full-1"].update(f1=6, em=0, nll=10)
    scores["lora-1"].update(em=4, nll=6)
    winners = qa_study.choose(cfg, scores)
    assert winners["full"]["trial_id"] == "full-1"
    assert winners["lora"]["trial_id"] == "lora-1"
    assert winners["full-73"]["seed"] == 73
    assert winners["full-73"]["lr"] == winners["full"]["lr"]
    scores["lora-1"].update(em=3, nll=3)
    assert qa_study.choose(cfg, scores)["lora"]["trial_id"] == "lora-1"
    scores["lora-1"].update(nll=4)
    assert qa_study.choose(cfg, scores)["lora"]["trial_id"] == "lora-0"


@pytest.mark.parametrize("override", [
    {"objective": "minimize_validation_nll"}, {"device": "tpu"}, {"precision": "bfloat16"},
    {"updates": 0}, {"accumulation": False}, {"confirmation_seeds": [23]}, {"bogus": 1},
    {"full_rates": [1e-5]}, {"lora_rates": [1e-4, 1e-4]}, {"clip": 0},
])
def test_bad_study_rejected(override):
    with pytest.raises(ValueError):
        qa_protocol.validate(CONFIG | override)


def test_source_is_opt_in_and_downloads_are_hash_checked(monkeypatch, tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    f = model / "config.json"
    f.write_bytes(b"clean")
    monkeypatch.setattr(qa_source, "HASHES", {"model/config.json": file_sha256(f)})
    f.unlink()
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(b"wrong" if len(calls) == 1 else b"clean")

    monkeypatch.setattr(qa_source, "urlopen", fetch)
    with pytest.raises(ValueError, match="Download SHA-256"):
        qa_source.acquire(tmp_path)
    assert not f.exists()
    assert qa_source.acquire(tmp_path) == qa_source.acquire(tmp_path)
    assert len(calls) == 2 and all(qa_source.REVISION in url for url in calls)
    (model / "added_tokens.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected"):
        qa_source.verify(tmp_path)
    (model / "added_tokens.json").unlink()
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        qa_source.acquire(tmp_path)
    assert f.read_bytes() == b"changed"


def local_source(source, monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(1)
    raw = Tokenizer(models.BPE({v: i for i, v in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="<s>", eos_token="</s>", pad_token="</s>",
        chat_template=("{% for m in messages %}{{bos_token + m.role + m.content + eos_token}}"
                       "{% endfor %}{% if add_generation_prompt %}{{bos_token + 'assistant'}}{% endif %}"),
    )
    tok.save_pretrained(source / "model")
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tok), max_position_embeddings=320, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    ))
    model.save_pretrained(source / "model")
    for split, titles in [("train", ["Cat", "Dog"]), ("dev", ["Bee"])]:
        articles = []
        for t in titles:
            qas = [dict(id=t, question="Which animal?", answers=[dict(text=t)])]
            articles.append(dict(title=t, paragraphs=[dict(context=t, qas=qas)]))
        atomic_json(source / f"{split}-v1.1.json", dict(version="1.1", data=articles))
    monkeypatch.setattr(qa_source, "HASHES", qa_protocol.hashes(source))
    monkeypatch.setattr(qa_source, "MODEL", "local-random-fixture")
    monkeypatch.setattr(qa_source, "REVISION", "test")
    monkeypatch.setattr(qa_source, "urlopen", lambda *a, **kw: pytest.fail("Unexpected network"))


def test_offline_cli_freeze_replay_and_final_isolation(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source"
    local_source(source, monkeypatch)
    out = tmp_path / "study"
    config = tmp_path / "config.json"
    cfg = dict(CONFIG, threads=1, train_size=1, validation_size=1, final_size=1, updates=1,
               micro_batch=1, accumulation=1, max_new_tokens=2, confirmation_seeds=[45])
    atomic_json(config, cfg)

    def cli(command, *args):
        main([command, *args])
        return json.loads(capsys.readouterr().out)

    path = ("--source", str(source))
    study = (*path, "--study", str(out))
    prepare = ("qa-prepare", *path, "--config", str(config), "--output", str(out))
    cli("qa-acquire", *path)
    assert cli(*prepare) == cli(*prepare)
    atomic_json(config, dict(cfg, updates=2))
    with pytest.raises(ValueError, match="Different frozen"):
        cli(*prepare)
    capsys.readouterr()
    original = manifest_at(out)
    with pytest.raises(ValueError, match="separate"):
        qa_protocol.prepare_study(source, source / "study", cfg)
    calls = []

    def worker(source, out, phase, trial):
        calls.append((phase, trial["trial_id"]))
        qa_worker.work(source, out, phase, trial)

    # Use a real tiny model in-process here. The release comparison uses subprocesses.
    monkeypatch.setattr(qa_study, "run_worker", worker)
    held = out / "data/final.json"
    original_rows = read(held)
    held.unlink()
    chosen = cli("qa-train", *study)
    assert len(calls) == 7 and all(phase == "train" for phase, _ in calls)
    assert not (out / "final").exists()
    changed = deepcopy(original_rows)
    changed[0]["answers"] = ["different answer"]
    atomic_json(held, changed)
    assert cli("qa-train", *study) == chosen and len(calls) == 7
    with pytest.raises(ValueError, match="Modified QA split"):
        qa_protocol.split_rows(out, original, "final")
    atomic_json(held, original_rows)
    locked = read(out / "selection.json")
    atomic_json(out / "selection.json", dict(locked, selected={}))
    with pytest.raises(ValueError, match="Locked selection"):
        cli("qa-evaluate", *study)
    atomic_json(out / "selection.json", locked)
    full = out / "trials" / chosen["selected"]["full"] / "model" / "config.json"
    saved = full.read_bytes()
    full.write_bytes(b"altered")
    with pytest.raises(ValueError, match="Changed checkpoint"):
        cli("qa-evaluate", *study)
    full.write_bytes(saved)
    capsys.readouterr()
    result = cli("qa-evaluate", *study)
    assert set(result["final"]) == {"base", "full", "lora", "full-45", "lora-45"}
    assert len(calls) == 7 + 4 + 5
    assert cli("qa-evaluate", *study) == result and len(calls) == 16
    assert manifest_at(out) == original
    source.rename(tmp_path / "offline")
    final = out / "final/lora.json"
    row = read(final)
    row["metrics"]["em"] = -1
    row["records"][0]["em"] = -1
    atomic_json(final, row)
    assert cli("qa-rescore", "--study", str(out)) == result
    row["records"].clear()
    atomic_json(final, row)
    with pytest.raises(ValueError, match="complete"):
        cli("qa-rescore", "--study", str(out))
    changed = deepcopy(original)
    changed["config"]["rank"] = 20
    atomic_json(out / "manifest.json", changed)
    with pytest.raises(ValueError, match="Changed QA"):
        manifest_at(out)


def test_legacy_study_compatibility_is_limited_to_reviewed_files(tmp_path, monkeypatch):
    from llm_tuning import legacy
    original = legacy.implementation_digest(tmp_path)
    atomic_json(tmp_path / "manifest.json", {"implementation_digest": legacy.BASELINE})
    assert legacy.implementation_digest(tmp_path) == legacy.BASELINE
    monkeypatch.setattr(legacy, "REVIEWED", fingerprint(["changed implementation"]))
    assert legacy.implementation_digest(tmp_path) == original != legacy.BASELINE
