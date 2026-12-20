"""Serial QA trials, validation-only decisions and separate finalization."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .qa_metrics import paired, summarize
from .qa_protocol import MODES, lock, manifest_at, read
from .qa_worker import checkpoint
from .utils import atomic_json, file_sha256, trial_attempt


def candidates(config):
    yield {"trial_id": "base", "mode": "base", "seed": config["seed"]}
    for mode in MODES:
        for i, rate in enumerate(config[f"{mode}_rates"]):
            yield {"trial_id": f"{mode}-{i}", "mode": mode, "seed": config["seed"], "lr": rate}


def run_worker(source, out, phase, trial):
    """Load each model in isolation, including for the confirmation replay."""
    name = trial["trial_id"]
    print(f"{phase} {name}", file=sys.stderr, flush=True)
    args = [sys.executable, "-m", "llm_tuning.qa_worker", str(source), str(out),
            phase, json.dumps(trial, allow_nan=False)]
    with trial_attempt(out / "attempts" / name / phase, name, trial, 1):
        subprocess.run(args, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1",
                                            "TOKENIZERS_PARALLELISM": "false"})


def validate_report(report, manifest, trial, split):
    if report["signature"] != manifest["signature"] or any(report[k] != v for k, v in trial.items()):
        raise ValueError("Incompatible QA trial")
    scores = summarize(report["records"], expected_ids=manifest["ids"][split])
    if scores != report["metrics"] or report["records"][0]["checkpoint"] != report["checkpoint"]:
        raise ValueError("QA results differ from recorded generations")
    return scores


def measure(source, out, manifest, trial):
    path = out / "validation" / (trial["trial_id"] + ".json")
    if not path.exists():
        start = time.perf_counter()
        run_worker(source, out, "train", trial)
        result = read(path)
        result["elapsed_seconds"] = time.perf_counter() - start
        atomic_json(path, result)
    result = read(path)
    validate_report(result, manifest, trial, "validation")
    return result


def choose(config, scores):
    """Admit validation summaries only. A tie never consults the final split."""
    trials = list(candidates(config))

    def key(trial):
        name = trial["trial_id"]
        m = scores[name]
        return -m["f1"], -m["em"], m["nll"], name

    arms = {"base": trials[0]}
    for mode in MODES:
        arms[mode] = min((t for t in trials if t["mode"] == mode), key=key)
    for seed in config["confirmation_seeds"]:
        for mode in MODES:
            name = f"{mode}-{seed}"
            if name in {t["trial_id"] for t in trials}:
                raise ValueError("Confirmation seed collides with a trial ID")
            arms[name] = dict(arms[mode], seed=seed, trial_id=name)
    return arms


def select(out, manifest):
    cfg = manifest["config"]
    if "search" in cfg:
        raise ValueError("Search is validation-only")
    scores, files = {}, {}
    for trial in candidates(cfg):
        name = trial["trial_id"]
        path = out / "validation" / f"{name}.json"
        scores[name] = validate_report(read(path), manifest, trial, "validation")
        files[name] = file_sha256(path)
    arms = choose(cfg, scores)
    return {"signature": manifest["signature"], "arms": arms, "validation_files": files,
            "selected": {m: arms[m]["trial_id"] for m in ("base", *MODES)},
            "rule": manifest["selection"]}


def discard(out, name):
    """Only remove matching files made by this run, never arbitrary directories."""
    folder = out / "trials" / name / "model"
    if not folder.exists():
        return
    files = read(out / "training" / f"{name}.json")["files"]
    for path in folder.iterdir():
        if path.name not in files or path.is_symlink() or file_sha256(path) != files[path.name]:
            raise ValueError("Unexpected file in losing checkpoint")
        path.unlink()
    folder.rmdir()


def train_study(source, out, manifest):
    cfg = manifest["config"]
    if "search" in cfg:
        raise ValueError("Run qa-search for a search profile")
    for trial in candidates(cfg):
        measure(source, out, manifest, trial)
    selection = select(out, manifest)
    lock(out / "selection.json", selection)
    for trial in candidates(cfg):
        if trial["trial_id"] not in selection["selected"].values():
            discard(out, trial["trial_id"])
    for name, trial in selection["arms"].items():
        if name not in selection["selected"]:
            measure(source, out, manifest, trial)
    return selection


def evaluate_study(source, out, manifest):
    selection = read(out / "selection.json")
    if select(out, manifest) != selection:
        raise ValueError("Locked selection changed")
    replay = {}
    for trial in selection["arms"].values():
        name = trial["trial_id"]
        if name == "base":
            continue
        path = out / "replay" / f"{name}.json"
        identity = checkpoint(out, name)[1]
        if not path.exists():
            run_worker(source, out, "replay", trial)
        report = read(path)
        validation = read(out / "validation" / f"{name}.json")
        validate_report(validation, manifest, trial, "validation")
        if (report["signature"] != manifest["signature"] or
                report["checkpoint"] != identity or validation["checkpoint"] != identity):
            raise ValueError("Validation identity changed")
        replay[name] = file_sha256(path)
    lock(out / "verified.json", {"selection": file_sha256(out / "selection.json"), "replay": replay})
    for arm, trial in selection["arms"].items():
        path = out / "final" / f"{arm}.json"
        if not path.exists():
            if (out / "summary.json").exists():
                raise ValueError("Finalized study is missing a report")
            run_worker(source, out, "final", trial)
        result = read(path)
        validate_report(result, manifest, trial, "final")
        if result["checkpoint"] != checkpoint(out, trial["trial_id"])[1]:
            raise ValueError("Inconsistent final checkpoint")
    result = rescore(out)
    lock(out / "summary.json", result)
    return result


def rescore(out):
    """Rebuild the tables from per-ID continuations, never from cached scores."""
    manifest = manifest_at(out)
    cfg = manifest["config"]
    selection = read(out / "selection.json")
    if selection["signature"] != manifest["signature"]:
        raise ValueError("Unknown QA selection")
    reports = {}
    result = {}
    for split, names in [
        ("validation", [t["trial_id"] for t in candidates(cfg)] +
         [n for n in selection["arms"] if n not in selection["selected"]]),
        ("final", selection["arms"]),
    ]:
        reports = {n: read(out / split / f"{n}.json") for n in names}
        for name, report in reports.items():
            expected = name if split == "validation" else selection["arms"][name]["trial_id"]
            if report["signature"] != manifest["signature"] or report["trial_id"] != expected:
                raise ValueError("Report does not belong to this study")
        result[split] = {n: summarize(r["records"], expected_ids=manifest["ids"][split])
                         for n, r in reports.items()}
    if selection["arms"] != choose(cfg, result["validation"]):
        raise ValueError("Rescored validation changes the frozen decision")
    result["paired"] = {}
    for seed in [cfg["seed"], *cfg["confirmation_seeds"]]:
        suffix = "" if seed == cfg["seed"] else f"-{seed}"
        result["paired"][str(seed)] = paired(
            reports["base"]["records"], *(reports[m + suffix]["records"] for m in MODES)
        )
    return result


def run(args):
    from . import qa_source
    from .qa_protocol import prepare_study

    if args.command == "qa-rescore":
        return rescore(Path(args.study))
    source = Path(args.source)
    if args.command == "qa-acquire":
        return qa_source.acquire(source)
    if args.command == "qa-prepare":
        return prepare_study(source, Path(args.output), read(Path(args.config)))
    out = Path(args.study)
    manifest = manifest_at(out, source)
    if args.command == "qa-pilot":
        result = {}
        for mode in MODES:
            trial = next(t for t in candidates(manifest["config"]) if t["mode"] == mode)
            trial["trial_id"] = f"pilot-{mode}"
            run_worker(source, out, "pilot", trial)
            result[mode] = read(out / "training" / f"pilot-{mode}.json")
            discard(out, trial["trial_id"])
        return result
    if args.command == "qa-train":
        return train_study(source, out, manifest)
    if args.command == "qa-search":
        from .qa_search import run_search
        return run_search(source, out, manifest)
    return evaluate_study(source, out, manifest)
