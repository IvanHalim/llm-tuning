"""Paired real-training studies, with a validation-only selection rule fixed in JSON."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import statistics
import time

from .study import Study, StudyConfig
from .utils import atomic_json, environment, fingerprint


def trajectory(events, final_budget):
    """Charge every observation, but admit only finished configurations to the incumbent."""
    rows, best = [], None
    steps = tokens = slots = 0
    for event in events:
        steps += event["added_steps"]
        tokens += event["added_target_tokens"]
        slots += event["added_input_slots"]
        if event["budget"] == final_budget:
            loss = event["validation_nll"]
            best = loss if best is None else min(loss, best)
        rows.append({"trial_id": event["trial_id"], "params": event["params"], "budget": event["budget"],
                     "validation_nll": event["validation_nll"], "best_so_far": best,
                     "updates": steps, "target_tokens": tokens, "input_slots": slots})
    return rows


def run_comparison(protocol, output, *, finalize=False):
    output = Path(output)
    manifest = output / "protocol.json"
    for name in ("search_seeds", "training_seeds", "confirmation_seeds"):
        seeds = protocol[name]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError(f"{name} must contain distinct seeds")
    if set(protocol["training_seeds"]) & set(protocol["confirmation_seeds"]):
        raise ValueError("Confirmation and search-training seeds must be disjoint")
    arms = protocol["arms"]
    names = [arm["name"] for arm in arms]
    if (len(set(names)) != len(names) or protocol["reference"] not in names or not protocol["eligible"]
            or not set(protocol["eligible"]) <= set(names)):
        raise ValueError("Specify distinct arm names and valid eligible methods")
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("Different comparison protocol in this output directory")
    atomic_json(manifest, protocol)
    common = protocol["study"]
    runs, anchor = [], {}
    for search_seed, train_seed in itertools.product(protocol["search_seeds"], protocol["training_seeds"]):
        for arm in arms:
            name = arm["name"]
            overrides = {k: v for k, v in arm.items() if k != "name"}
            cfg = StudyConfig(**{**common, **overrides, "seed": search_seed,
                                 "training": {**common["training"], "seed": train_seed}})
            folder = output / "studies" / f"search-{search_seed}-train-{train_seed}" / name
            study = Study(cfg, folder)
            timing_file = folder / "comparison-time.json"
            began = time.perf_counter()
            resumed = (folder / "trials").exists()
            summary = study.run()
            if not timing_file.exists():
                atomic_json(timing_file, {"elapsed_seconds": time.perf_counter() - began,
                                         "resumed": resumed})
            trace = trajectory(json.loads((folder / "events.json").read_text()), cfg.max_steps)
            runs.append({"arm": name, "search_seed": search_seed, "training_seed": train_seed,
                         "best": summary["best"]["params"], "validation_nll": trace[-1]["best_so_far"],
                         "trials": summary["trials"], "updates": summary["optimizer_updates"],
                         "target_tokens": summary["target_tokens"], "input_slots": summary["input_slots"],
                         "train_seconds": summary["train_seconds"], **json.loads(timing_file.read_text()),
                         "study_signature": study.signature, "trajectory": trace})
            if (search_seed, train_seed) == (protocol["search_seeds"][0], protocol["training_seeds"][0]):
                anchor[name] = study
    paired = {(r["search_seed"], r["training_seed"]): r["validation_nll"]
              for r in runs if r["arm"] == protocol["reference"]}
    stats = {}
    for name in names:
        rows = [r for r in runs if r["arm"] == name]
        losses = [r["validation_nll"] for r in rows]
        delta = [r["validation_nll"] - paired[r["search_seed"], r["training_seed"]] for r in rows]
        if name in protocol["eligible"] and any((r["updates"], r["input_slots"]) !=
                (protocol["matched_updates"], protocol["matched_input_slots"]) for r in rows):
            raise ValueError(f"Resource mismatch in eligible arm {name}")
        stats[name] = {"mean_validation_nll": statistics.mean(losses),
                       "sd_validation_nll": statistics.stdev(losses) if len(losses) > 1 else None,
                       "mean_paired_delta": statistics.mean(delta), "paired_deltas": delta,
                       "wins_against_reference": sum(d < 0 for d in delta)}
    winner = min(protocol["eligible"], key=lambda name: (stats[name]["mean_validation_nll"], name))
    study = anchor[winner]
    best = study.run()["best"]
    selection = {"arm": winner, "trial_id": best["trial_id"], "params": best["params"],
                 "anchor_search_seed": protocol["search_seeds"][0], "anchor_training_seed": protocol["training_seeds"][0],
                 "confirmation_seeds": protocol["confirmation_seeds"], "study_signature": study.signature,
                 "protocol_digest": fingerprint(protocol)}
    lock = output / "selection.json"
    if lock.exists() and json.loads(lock.read_text()) != selection:
        raise ValueError("Replayed validation selection differs from the saved decision")
    atomic_json(lock, selection)
    result = {"environment": environment(), "protocol": protocol, "runs": runs, "arms": stats, "selection": selection}
    atomic_json(output / "comparison.json", result)
    if finalize:
        confirmation = study.finalize(protocol["confirmation_seeds"])
        atomic_json(output / "final-test.json", {"selection": selection, **confirmation})
    return result
