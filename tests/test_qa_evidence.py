"""Evidence can be audited without downloads or HF packages."""
from pathlib import Path

import pytest

from llm_tuning.qa_protocol import manifest_at, read
from llm_tuning.qa_study import rescore
from llm_tuning.utils import file_sha256, fingerprint

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,profile", [("qa", "primary"), ("qa-quick", "quick"), ("qa-search", "search")])
def test_release_evidence_accounts_for_every_question(name, profile):
    folder = ROOT / "examples" / name
    manifest = manifest_at(folder)
    cfg = read(ROOT / "configs" / f"qa-{profile}.json")
    assert cfg == manifest["config"]
    for split, ids in manifest["ids"].items():
        info = manifest["audit"][split]
        assert len(ids) == len(set(ids)) == info["retained"] == cfg[f"{split}_size"]
        assert info["source_questions"] == len(ids) + sum(info["excluded"].values())
        assert fingerprint(ids) == info["ids_sha256"]
    for path in (folder / "training").glob("*.json"):
        train = read(path)
        assert train["updates"] == len(train["history"]) == cfg["updates"]
        assert train["examples"] == cfg["micro_batch"] * cfg["accumulation"] * cfg["updates"]
        assert train["signature"] == manifest["signature"]
        assert sum(r["target_tokens"] for r in train["history"]) == train["target_tokens"]
        assert sum(r["input_tokens"] for r in train["history"]) == train["input_tokens"]
        trial = read(folder / "validation" / path.name)
        assert trial["checkpoint"] == fingerprint(train["files"])
    if profile == "search":
        traces = read(folder / "search.json")
        assert not (folder / "final").exists()
        startup = cfg["search"]["startup"]
        assert traces["tpe"][:startup] == traces["random"][:startup]
        assert len(traces["tpe"]) == len(traces["random"]) == cfg["search"]["trials"]
        assert all(t["phase"] == "adaptive" for t in traces["tpe"][startup:])
    else:
        assert rescore(folder) == read(folder / "summary.json")
        lock = read(folder / "verified.json")
        assert lock["selection"] == file_sha256(folder / "selection.json")
        for trial, digest in lock["replay"].items():
            assert file_sha256(folder / "replay" / f"{trial}.json") == digest
