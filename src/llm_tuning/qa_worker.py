"""Fresh, offline process for a single trial, validation reload or final assessment."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

from . import qa_engine, qa_source
from .qa_metrics import score, summarize
from .qa_protocol import hashes, manifest_at, read, split_rows
from .utils import atomic_json, fingerprint, trial_attempt


def checkpoint(out, trial_id):
    if trial_id == "base":
        return None, qa_source.HASHES["model/model.safetensors"]
    saved = out / "trials" / trial_id / "model"
    expected = read(out / "training" / f"{trial_id}.json")["files"]
    if hashes(saved) != expected:
        raise ValueError(f"Changed checkpoint for {trial_id}")
    return saved, fingerprint(expected)


def evaluation(source, out, manifest, trial, split):
    name, mode = trial["trial_id"], trial["mode"]
    saved, identity = checkpoint(out, name)
    rows = split_rows(out, manifest, split)
    tokenizer = qa_source.tokenizer(source)
    cfg = manifest["config"].copy()
    cfg["device"] = cfg.get("eval_device", cfg["device"])
    records, resources = qa_engine.evaluate(
        cfg, source / "model", tokenizer, rows, mode, saved
    )
    resources["device"] = cfg["device"]
    for record, row in zip(records, rows, strict=True):
        if record["id"] != row["id"]:
            raise ValueError("Mismatched question ID")
        record.update(title=row["title"], context_id=row["context_id"], answers=row["answers"],
                      checkpoint=identity, input_tokens=len(row["prefix"]))
        record.update(score(record["prediction"], row["answers"]))
    metrics = summarize(records, expected_ids=manifest["ids"][split])
    return {**trial, "signature": manifest["signature"], "records": records,
            "metrics": metrics, "resources": resources, "checkpoint": identity}


def check_replay(original, replay):
    if original["checkpoint"] != replay["checkpoint"]:
        raise ValueError("Changed selected checkpoint")
    for a, b in zip(original["records"], replay["records"], strict=True):
        if (a["id"] != b["id"] or a["token_ids"] != b["token_ids"]
                or a["prediction"] != b["prediction"]
                or not math.isclose(a["nll_sum"] / a["target_tokens"],
                                    b["nll_sum"] / b["target_tokens"], rel_tol=0, abs_tol=1e-5)):
            raise ValueError("Selected validation replay differs")


def work(source, out, phase, trial):
    start = time.perf_counter()
    manifest = manifest_at(out, source)
    cfg = manifest["config"].copy()
    name, mode = trial["trial_id"], trial["mode"]
    folder = out / "trials" / name
    if phase == "pilot":
        cfg.update(updates=3, checkpoint_every=2)
    if "rank" in trial:
        cfg.update(rank=trial["rank"], alpha=2 * trial["rank"])
    cfg["seed"] = trial["seed"]
    signature = manifest["signature"]
    with trial_attempt(folder / phase, name, trial, cfg["updates"]):
        if phase in {"train", "pilot"} and mode != "base":
            path = out / "training" / f"{name}.json"
            if not path.exists():
                rows = split_rows(out, manifest, "train")
                stats = qa_engine.train(cfg, source / "model", rows, mode, trial["lr"],
                                        folder, signature)
                atomic_json(path, {**trial, **stats, "signature": signature,
                                   "files": hashes(folder / "model")})
            saved = read(path)
            if saved["signature"] != signature or any(saved[k] != v for k, v in trial.items()):
                raise ValueError("Incompatible trained trial")
            if phase == "pilot":
                return
        if phase == "final":
            frozen = read(out / "selection.json")
            if (frozen["signature"] != signature or trial not in frozen["arms"].values()
                    or not (out / "verified.json").exists()):
                raise ValueError("Require locked, verified selection")
            key = next(k for k, v in frozen["arms"].items() if trial == v)
            path = out / "final" / f"{key}.json"
            if path.exists():
                raise ValueError("Final assessment already committed")
            result = evaluation(source, out, manifest, trial, "final")
        elif phase in {"train", "replay"}:
            result = evaluation(source, out, manifest, trial, "validation")
            if phase == "replay":
                check_replay(read(out / "validation" / f"{name}.json"), result)
                del result["records"]
            path = out / ("validation" if phase == "train" else "replay") / f"{name}.json"
        else:
            raise ValueError("Unknown worker phase")
        result["worker_seconds"] = time.perf_counter() - start
        atomic_json(path, result)


if __name__ == "__main__":
    work(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]))
