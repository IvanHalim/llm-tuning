from dataclasses import asdict
import json

import pytest

from llm_tuning.cli import main
from llm_tuning.comparison import run_comparison, trajectory
from llm_tuning.study import Study, StudyConfig
from llm_tuning.training import TrainConfig, Trainer


def test_partial_rungs_cannot_win():
    def event(trial, budget, score, added):
        return {"trial_id": trial, "params": {}, "budget": budget, "validation_nll": score,
                "added_steps": added, "added_target_tokens": added, "added_input_slots": added}
    curve = trajectory([event("a", 1, .01, 1), event("b", 1, 2, 1), event("a", 3, .5, 2)], 3)
    assert [r["best_so_far"] for r in curve] == [None, None, .5]
    assert [r["updates"] for r in curve] == [1, 2, 4]


def test_compare_locks_validation_before_confirmation(corpus, model_config, tmp_path, monkeypatch):
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"splits": corpus.splits}))
    protocol = {"study": {"corpus_path": str(data), "model": asdict(model_config), "training": {"batch_size": 1},
                          "max_steps": 2, "min_steps": 1, "trials": 2},
                "arms": [{"name": "random", "method": "random"}, {"name": "bayes", "method": "bayes"}],
                "reference": "random", "eligible": ["random", "bayes"],
                "matched_updates": 4, "matched_input_slots": 4 * model_config.block_size,
                "search_seeds": [3, 4], "training_seeds": [5, 6], "confirmation_seeds": [11, 12]}
    out = tmp_path / "results"
    original = Trainer.evaluate_test
    calls = []
    def guarded_test(self):
        assert (out / "selection.json").exists()
        calls.append(self.config.seed)
        return original(self)
    monkeypatch.setattr(Trainer, "evaluate_test", guarded_test)
    result = run_comparison(protocol, out)
    assert not calls and len(result["runs"]) == 8
    assert not (out / "final-test.json").exists()
    selection = result["selection"]
    assert (selection["anchor_search_seed"], selection["anchor_training_seed"]) == (3, 5)
    assert selection["arm"] == "bayes"  # Both policies use the same random startup. Alphabetical tie.
    run_comparison(protocol, out, finalize=True)
    run_comparison(protocol, out, finalize=True)
    assert calls == [11, 12]
    with pytest.raises(ValueError, match="Different comparison"):
        run_comparison({**protocol, "matched_updates": 77}, out)


def test_changing_only_test_labels_cannot_change_proposals_or_winner(corpus, model_config, tmp_path):
    def search(label):
        splits = {**corpus.splits, "test": [{"prompt": "private query", "response": label}]}
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps({"splits": splits}))
        study = Study(StudyConfig(method="tpe", trials=6, max_steps=2, min_steps=1, corpus_path=str(path),
                                  model=asdict(model_config)), tmp_path / label)
        best = study.run()["best"]
        return [(e["params"], e["validation_nll"]) for e in study.events], best["trial_id"]
    assert search("alpha") == search("beta")


def test_conditional_cli_replay_finalize(corpus, model_config, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"splits": corpus.splits}))
    base = tmp_path / "base.pt"
    Trainer(corpus, model_config, TrainConfig(max_steps=1)).train_to(1, checkpoint=base)
    lr = {"kind": "float", "low": .001, "high": .02, "log": True}
    spec = {"selector": "mode", "branches": {"lora": {"lora_rank": {"kind": "int", "low": 2, "high": 4},
                                                     "learning_rate": lr}, "full": {"learning_rate": lr}}}
    cfg = {"method": "tpe", "space": spec, "base_checkpoint": str(base), "corpus_path": str(data),
           "trials": 8, "model": asdict(model_config), "max_steps": 2, "min_steps": 1}
    out = tmp_path / "conditional"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    main(["study", "--config", str(path), "--output", str(out)])
    first = json.loads(capsys.readouterr().out)
    rows = json.loads((out / "events.json").read_text())
    assert {row["params"]["mode"] for row in rows} == {"full", "lora"}
    assert all(("lora_rank" in row["params"]) == (row["params"]["mode"] == "lora") for row in rows)
    (out / "summary.json").unlink()
    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "train_to", lambda *a, **kw: pytest.fail("retrained a committed trial"))
        sorted_cfg = json.loads((out / "manifest.json").read_text())["config"]
        assert Study(StudyConfig(**sorted_cfg), out).run() == first
    main(["finalize", "--study", str(out), "--seeds", "100"])
    assert json.loads(capsys.readouterr().out)["requested_seeds"] == [100]
    with pytest.raises(ValueError, match="method=tpe"):
        StudyConfig(**{**cfg, "method": "random"})


def test_initialization_failure_is_recorded(corpus, model_config, tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"splits": corpus.splits}))
    study = Study(StudyConfig(method="random", max_steps=2, min_steps=1, corpus_path=str(path),
                              training={"mode": "lora"}, model=asdict(model_config)), tmp_path / "fail")
    with pytest.raises(ValueError, match="pretrained"):
        study.run()
    folder = study.output / "trials/random-0000"
    assert json.loads((folder / "failure.json").read_text())["status"] == "failed"
    assert not (folder / "metrics-2.json").exists()
