"""Immutable local study inputs. No network operations or training here."""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import __version__, qa_data, qa_source
from .utils import atomic_json, environment, file_sha256, fingerprint

MODES = ("full", "lora")
SPLITS = ("train", "validation", "final")
RULE = "maximize_validation_f1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lock(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Different frozen QA decision or protocol at {path}")
    else:
        atomic_json(path, value)


def hashes(folder):
    paths = sorted(folder.rglob("*"))
    if not paths or any(p.is_symlink() for p in paths):
        raise ValueError(f"Missing or linked QA model files at {folder}")
    return {p.relative_to(folder).as_posix(): file_sha256(p) for p in paths if p.is_file()}


def validate(config):
    integers = {"threads", "train_size", "validation_size", "final_size", "context_limit",
                "max_new_tokens", "micro_batch", "accumulation", "eval_batch", "updates",
                "checkpoint_every", "rank", "alpha"}
    fields = integers | {"split_seed", "seed", "confirmation_seeds", "device", "precision",
                         "weight_decay", "clip", "dropout", "target_modules", "full_rates",
                         "lora_rates", "objective"}
    if fields - config.keys() or config.keys() - fields - {"search", "eval_device"}:
        raise ValueError(f"Unexpected or missing settings: {(fields ^ config.keys()) - {'search', 'eval_device'}}")
    if any(type(config[k]) is not int or config[k] <= 0 for k in integers):
        raise ValueError("Positive integer budgets required")
    if config["device"] not in {"cpu", "mps", "cuda"} or config["precision"] != "float32":
        raise ValueError("QA supports cpu, mps or cuda in float32")
    if config.get("eval_device", "cpu") not in {"cpu", "mps", "cuda"}:
        raise ValueError("Unknown QA evaluation device")
    if config["objective"] != RULE or config["context_limit"] > 8192:
        raise ValueError("Require validation F1 and a supported SmolLM2 context")
    if not (0 <= config["dropout"] < 1 and config["weight_decay"] >= 0 and config["clip"] > 0):
        raise ValueError("Invalid optimizer or dropout")
    seeds = [config["seed"], *config["confirmation_seeds"]]
    if len(seeds) != len(set(seeds)) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Training seeds must be distinct nonnegative integers")
    if not isinstance(config["target_modules"], list) or not config["target_modules"]:
        raise ValueError("Specify LoRA target modules")
    for mode in MODES:
        rates = config[f"{mode}_rates"]
        if len(set(rates)) != len(rates) or len(rates) < 2 or not all(
                math.isfinite(v) and v > 0 for v in rates):
            raise ValueError("Need at least two distinct positive learning rates per mode")
    if "search" in config:
        s = config["search"]
        if not (2 <= s["startup"] < s["trials"] and 0 < s["low"] < s["high"]
                and min(s["ranks"]) > 0 and s["candidates"] > 1 and s["seed"] != config["seed"]):
            raise ValueError("Invalid adaptive search budget or prior")


def implementation():
    package = Path(__file__).parent
    files = [*package.glob("qa_*.py"), *(package / f"{n}.py" for n in
             ("space", "tpe", "data", "utils"))]
    env = environment()
    return {
        "version": __version__, "files": {p.name: file_sha256(p) for p in files},
        "python": env["python"], "platform": env["platform"],
        "versions": {k: env["packages"].get(k) for k in
                     ("torch", "transformers", "peft", "tokenizers", "accelerate", "numpy", "scipy")},
    }


def prepare_study(source, out, config):
    validate(config)
    if out.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(out.resolve()):
        raise ValueError("Use separate source and study directories")
    qa_source.verify(source)
    card = qa_source.read_source(source)
    tok = qa_source.tokenizer(source)
    splits, audit = qa_data.prepare(source / "train-v1.1.json", source / "dev-v1.1.json", tok, config)
    manifest = {
        "config": config, "sources": card, "implementation": implementation(),
        "ids": {s: [r["id"] for r in rows] for s, rows in splits.items()},
        "audit": audit, "prompt": qa_data.PROMPT, "mask": qa_data.MASK_VERSION,
        "template": tok.chat_template, "eos": tok.eos_token_id, "pad": tok.pad_token_id,
        "generation": {"max_new_tokens": config["max_new_tokens"], "do_sample": False,
                       "num_beams": 1, "use_cache": True, "padding_side": "left"},
        "selection": ["max validation F1", "max EM", "min response NLL", "min trial ID"],
        "optimizer": "AdamW constant LR, (0.9,0.999), eps=1e-8, decay ndim>=2, norm clip",
        "reference": "first through EOT for NLL, maximum over all references for EM and F1",
        "final_split": "project-held-out subset of public SQuAD 1.1 development data",
    }
    manifest["signature"] = fingerprint(manifest)
    if (out / "manifest.json").exists():
        lock(out / "manifest.json", manifest)
    for split, rows in splits.items():
        lock(out / "data" / f"{split}.json", rows)
    lock(out / "manifest.json", manifest)
    return {"signature": manifest["signature"], "audit": audit}


def manifest_at(out, source=None):
    manifest = read(out / "manifest.json")
    sig = manifest.pop("signature")
    if fingerprint(manifest) != sig:
        raise ValueError("Changed QA study manifest")
    manifest["signature"] = sig
    if source is not None:
        if implementation() != manifest["implementation"]:
            raise ValueError("Incompatible QA implementation or environment")
        if qa_source.read_source(source) != manifest["sources"]:
            raise ValueError("Different QA source")
        qa_source.verify(source)
    return manifest


def split_rows(out, manifest, split):
    rows = read(out / "data" / f"{split}.json")
    if fingerprint(rows) != manifest["audit"][split]["split_sha256"]:
        raise ValueError(f"Modified QA split: {split}")
    return rows
