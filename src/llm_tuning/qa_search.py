"""A validation-only, paired LoRA search with shared startup observations."""
import time

import numpy as np

from .qa_protocol import lock, read
from .qa_study import measure
from .space import SearchSpace
from .tpe import IndependentTPE, split_trials
from .utils import atomic_json


def run_search(source, out, manifest):
    cfg = manifest["config"]
    s = cfg["search"]
    space = SearchSpace.from_dict({
        "lr": {"kind": "float", "low": s["low"], "high": s["high"], "log": True},
        "rank": {"kind": "categorical", "choices": s["ranks"]},
    })
    histories = {}
    for method in ("random", "tpe"):
        model = IndependentTPE(space, startup=s["startup"], candidates=s["candidates"])
        rng = np.random.default_rng(s["seed"])
        chosen, losses, trace = [], [], []
        elapsed = 0.0
        for i in range(s["trials"]):
            start = time.perf_counter()
            phase = "shared" if i < s["startup"] else ("adaptive" if method == "tpe" else "random")
            name = f"{phase}-{i}"
            detail = {}
            if phase == "adaptive":
                point = model.suggest(chosen, losses, rng)
                good, _ = split_trials(trace, losses)
                detail = {"good_ids": [r["trial_id"] for r in good],
                          "log_ratio": float(max(model.last_log_ratios))}
            else:
                point = model.prior.sample(rng)
            duration = time.perf_counter() - start
            trial = dict(trial_id=name, mode="lora", seed=cfg["seed"], **point)
            report = measure(source, out, manifest, trial)
            f1 = report["metrics"]["f1"]
            chosen.append(point)
            losses.append(-f1)  # Existing teaching TPE minimizes.
            path = out / "proposals" / f"{name}.json"
            if not path.exists():
                atomic_json(path, {"trial": trial, "seconds": duration})
            cost = read(path)
            if cost["trial"] != trial:
                raise ValueError("Different proposal on replay")
            elapsed += cost["seconds"] + report.get("elapsed_seconds", report["worker_seconds"])
            trace.append(dict(**trial, phase=phase, **detail, f1=f1,
                              incumbent=-min(losses), cumulative_updates=(i + 1) * cfg["updates"],
                              proposal_seconds=cost["seconds"], cumulative_seconds=elapsed))
        histories[method] = trace
    lock(out / "search.json", histories)
    return histories
