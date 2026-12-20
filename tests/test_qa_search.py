"""QA search decisions and transaction boundaries, with no model downloads or training."""
import json
from pathlib import Path

import numpy as np
import pytest

from llm_tuning import qa_protocol, qa_search, qa_study, qa_worker
from llm_tuning.qa_protocol import read
from llm_tuning.space import SearchSpace
from llm_tuning.tpe import IndependentTPE
from llm_tuning.utils import atomic_json, fingerprint


def _study(out, final_answer="red"):
    config = read(Path(__file__).resolve().parents[1] / "configs/qa-search.json")
    config.update(train_size=1, validation_size=1, final_size=1)
    qa_protocol.validate(config)
    manifest = dict(config=config, ids={}, audit={})
    for split in qa_protocol.SPLITS:
        answers = [final_answer] if split == "final" else ["blue"]
        rows = [dict(id=split, title=split, context_id=split, answers=answers,
                     prefix=[1, 3], target=[4, 2])]
        atomic_json(out / "data" / f"{split}.json", rows)
        manifest["ids"][split] = [split]
        manifest["audit"][split] = {"split_sha256": fingerprint(rows)}
    manifest["signature"] = fingerprint(manifest)
    atomic_json(out / "manifest.json", manifest)
    return manifest


def _points(trace):
    return [dict(lr=row["lr"], rank=row["rank"]) for row in trace]


def test_shared_starts_adapt_only_to_validation_and_charge_both_policies(tmp_path, monkeypatch):
    scores = {"shared-0": 10, "shared-1": 50, "shared-2": 30, "shared-3": 20,
              "random-4": 8, "random-5": 70, "adaptive-4": 60, "adaptive-5": 35}

    def measure(source, out, manifest, trial):
        return {"metrics": {"f1": scores[trial["trial_id"]]},
                "worker_seconds": 2.0, "elapsed_seconds": 3.0}

    monkeypatch.setattr(qa_search, "measure", measure)
    original = _study(tmp_path)
    cfg = original["config"]
    s = cfg["search"]
    history = qa_search.run_search(None, tmp_path, original)
    random, tpe = history["random"], history["tpe"]
    assert random[:4] == tpe[:4]
    assert [r["phase"] for r in tpe] == ["shared"] * 4 + ["adaptive"] * 2
    assert [r["phase"] for r in random] == ["shared"] * 4 + ["random"] * 2
    assert tpe[4]["good_ids"] == ["shared-1"]
    assert tpe[5]["good_ids"] == ["adaptive-4", "shared-1"]
    for trace in (random, tpe):
        for i, row in enumerate(trace, 1):
            assert row["mode"] == "lora" and row["seed"] == cfg["seed"] != s["seed"]
            assert row["incumbent"] == max(t["f1"] for t in trace[:i])
            assert row["cumulative_updates"] == i * cfg["updates"]
            overhead = sum(t["proposal_seconds"] for t in trace[:i])
            assert row["cumulative_seconds"] == pytest.approx(i * 3 + overhead)

    # Reproduce the log-prior stream and each density-ratio decision separately.
    space = SearchSpace.from_dict({
        "lr": dict(kind="float", low=s["low"], high=s["high"], log=True),
        "rank": dict(kind="categorical", choices=s["ranks"]),
    })
    sampler = IndependentTPE(space, startup=s["startup"], candidates=s["candidates"])
    rng = np.random.default_rng(s["seed"])
    assert _points(random) == [sampler.prior.sample(rng) for _ in random]
    rng = np.random.default_rng(s["seed"])
    for i, row in enumerate(tpe):
        proposed = sampler.suggest(_points(tpe[:i]), [-r["f1"] for r in tpe[:i]], rng)
        assert proposed == _points([row])[0]
        if i >= s["startup"]:
            assert row["log_ratio"] == max(sampler.last_log_ratios)

    other = tmp_path / "relabelled"
    changed = _study(other, final_answer="yellow")
    assert changed["signature"] != original["signature"]
    replay = qa_search.run_search(None, other, changed)
    for method, trace in history.items():
        assert _points(trace) == _points(replay[method])
    scores["shared-0"] = 90
    other = tmp_path / "new-validation"
    different = qa_search.run_search(None, other, _study(other))
    assert _points(different["random"]) == _points(random)
    assert _points(different["tpe"][:4]) == _points(tpe[:4])
    assert different["tpe"][4]["good_ids"] == ["shared-0"]
    assert _points(different["tpe"][4:]) != _points(tpe[4:])


@pytest.mark.parametrize("error,status", [
    (RuntimeError("simulated OOM"), "failed"),
    (KeyboardInterrupt(), "interrupted"),
])
def test_failed_search_resumes_committed_shared_trials(tmp_path, monkeypatch, error, status):
    manifest = _study(tmp_path)
    calls = []

    def in_process(args, *, check, env):
        assert check and env["HF_HUB_OFFLINE"] == "1"
        source, out, phase, trial = args[-4:]
        assert phase == "train"
        qa_worker.work(Path(source), Path(out), phase, json.loads(trial))

    def train(cfg, base, rows, mode, lr, folder, signature):
        assert mode == "lora" and [r["id"] for r in rows] == ["train"]
        assert cfg["alpha"] == 2 * cfg["rank"] and signature == manifest["signature"]
        calls.append(folder.name)
        if len(calls) == 2:
            raise error
        atomic_json(folder / "model" / "fixture.json", dict(rank=cfg["rank"], lr=lr))
        return {"updates": cfg["updates"]}

    def evaluate(cfg, base, tokenizer, rows, mode, saved):
        assert [r["id"] for r in rows] == ["validation"]
        assert read(saved / "fixture.json")["rank"] in cfg["search"]["ranks"]
        return [dict(id="validation", prediction="blue", target_tokens=2, nll_sum=1.0,
                     termination="eos", token_ids=[4, 2])], {}

    monkeypatch.setattr(qa_study.subprocess, "run", in_process)
    monkeypatch.setattr(qa_worker, "manifest_at", lambda out, source: qa_protocol.manifest_at(out))
    monkeypatch.setattr(qa_worker.qa_source, "tokenizer", lambda source: None)
    monkeypatch.setattr(qa_worker.qa_engine, "train", train)
    monkeypatch.setattr(qa_worker.qa_engine, "evaluate", evaluate)
    args = (tmp_path / "source", tmp_path, manifest)
    with pytest.raises(type(error)):
        qa_search.run_search(*args)
    failure = tmp_path / "trials/shared-1/train/failure.json"
    assert read(failure)["status"] == status
    assert read(failure)["error_type"] == type(error).__name__
    assert (tmp_path / "validation/shared-0.json").exists()
    assert not (tmp_path / "validation/shared-1.json").exists()
    assert not (tmp_path / "search.json").exists()

    result = qa_search.run_search(*args)
    assert not failure.exists()
    assert calls == ["shared-0", "shared-1", "shared-1", "shared-2", "shared-3",
                     "random-4", "random-5", "adaptive-4", "adaptive-5"]
    assert not (tmp_path / "final").exists()
    assert qa_search.run_search(*args) == result == read(tmp_path / "search.json")
    assert len(calls) == 9
    proposal = tmp_path / "proposals/shared-0.json"
    altered = read(proposal)
    altered["trial"]["rank"] += 1
    atomic_json(proposal, altered)
    with pytest.raises(ValueError, match="Different proposal"):
        qa_search.run_search(*args)


@pytest.mark.parametrize("override", [dict(trials=4), dict(candidates=1), dict(seed=23)])
def test_search_requires_adaptation_and_an_independent_seed(tmp_path, override):
    config = _study(tmp_path)["config"]
    config["search"].update(override)
    with pytest.raises(ValueError, match="adaptive search"):
        qa_protocol.validate(config)
