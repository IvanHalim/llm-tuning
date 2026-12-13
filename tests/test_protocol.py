import hashlib
from itertools import product
import json
from pathlib import Path
import re

import pytest
import torch

from llm_tuning.data import Corpus
from llm_tuning.fixtures import ACTIONS, DEVICES, NAMES, PROTOCOL, dataset
from llm_tuning.inference import DecodingConfig, filtered_logits, greedy_action_score
from llm_tuning.training import TrainConfig, Trainer, load_model


def test_device_groups_and_actions_across_both_stages():
    language = Corpus.load()
    instructions = Corpus.load(task="instructions")
    groups = {}
    for split in language.splits:
        reports = set()
        for row in language.splits[split]:
            name, device, state, action = re.match(
                r"The (\w+) (\w+) is (\w+)\. The operator will ([^.]+\.)", row["text"]).groups()
            assert action == ACTIONS[state].strip()
            reports.add((name, device, state))
        prompts = set()
        for row in instructions.splits[split]:
            key = re.fullmatch(r"Unit (\w+), (\w+), status (\w+)\.\nAction:", row["prompt"]).groups()
            assert row["response"] == ACTIONS[key[2]]
            prompts.add(key)
        assert reports == prompts
        groups[split] = prompts
    assert groups["train"].isdisjoint(groups["validation"] | groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])
    assert set.union(*groups.values()) == set(product(NAMES, DEVICES, ACTIONS))
    for k in range(3):
        assert {x[k] for x in groups["test"]} <= {x[k] for x in groups["train"]}
    assert language.protocol == instructions.protocol == PROTOCOL
    # The original held-out instruction prompts AND labels were retained, in order.
    assert hashlib.sha256(json.dumps(instructions.splits["test"], sort_keys=True).encode()).hexdigest() == (
        "63641c705327c0e39ecb6e89367bb2d1d7a0ad68dfa1458fd99106b5794ea634")


@pytest.mark.parametrize("task", ["language", "instructions"])
def test_fixture_reproduces_packaged_bytes(task):
    path = Path(__file__).resolve().parents[1] / "src/llm_tuning/resources" / f"{task}.json"
    assert path.read_bytes() == (json.dumps(dataset(task), indent=2) + "\n").encode()


def test_relabelled_split_and_unverified_checkpoint_rejected(corpus, model_config, tmp_path):
    generated = dataset("language")["splits"]
    generated["test"][0], generated["train"][0] = generated["train"][0], generated["test"][0]
    with pytest.raises(ValueError, match="partition"):
        Corpus(generated, protocol=PROTOCOL)
    cfg = TrainConfig(max_steps=1)
    path = tmp_path / "unknown.pt"
    Trainer(corpus, model_config, cfg).train_to(1, checkpoint=path)
    assert load_model(path).config == model_config
    with pytest.raises(ValueError, match="provenance"):
        Trainer(Corpus.load(task="instructions"), model_config, cfg, base_checkpoint=path)


def test_greedy_score_requires_entire_action_and_eos(monkeypatch):
    from llm_tuning.data import ByteTokenizer
    seq = ByteTokenizer().encode(" yes.")
    outputs = iter([seq, seq[:-1], [35] * 32])
    monkeypatch.setattr("llm_tuning.inference.generate", lambda *args: [next(outputs)])
    result = greedy_action_score(None, [{"prompt": "?", "response": r} for r in [" yes.", " yes.", " " * 32]])
    assert result["correct_actions"] == 1 and result["prompts"] == 3
    assert result["exact_match"] == 1 / 3


def test_nucleus_stops_at_exact_mass():
    result = filtered_logits(torch.zeros(1, 4), DecodingConfig(temperature=1, top_k=0, top_p=.5))
    assert torch.isfinite(result).sum() == 2
