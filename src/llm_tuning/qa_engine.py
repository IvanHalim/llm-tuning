"""Single-device FP32 QA updates and greedy decoding on verified local checkpoints.

The caller validates provenance and freezes the study signature. The engine only
sees the rows for the current phase. No Trainer, implicit loss shift or scheduler.
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

from .data import IGNORE
from .utils import atomic_torch, fingerprint


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _memory(device):
    """RSS is a process lifetime high-water mark. MPS exposes snapshots, not peaks."""
    result = {}
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["process_peak_rss_bytes"] = rss if sys.platform == "darwin" else 1024 * rss
    except ImportError:
        result["process_peak_rss_bytes"] = None
    if device == "cuda":
        result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    if device == "mps":
        result["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
        result["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
    return result


def _start(config, rows, *, generation=False):
    device = config["device"]
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif device == "mps" and torch.backends.mps.is_available():
        if not all(hasattr(torch.mps, k) for k in ("get_rng_state", "set_rng_state")):
            raise RuntimeError("This Torch build cannot restore MPS RNG state")
    elif device != "cpu":
        raise ValueError(f"Unknown or unavailable device: {device}")
    if not rows:
        raise ValueError("Empty QA split")
    _validate(rows)
    for row in rows:
        needed = max(len(row["target"]), config["max_new_tokens"] if generation else 0)
        if len(row["prefix"]) + needed > config["context_limit"]:
            raise ValueError("QA example exceeds declared context limit")
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    _sync(device)


def load_model(config, base: Path, mode: str, saved: Path | None = None, *, training=False):
    """Start a fresh full model or attach exactly one adapter to the immutable base."""
    from transformers import AutoModelForCausalLM

    if mode not in {"base", "full", "lora"} or (mode == "base" and (training or saved)):
        raise ValueError("Expected base (unchanged), full or lora")
    source = saved if mode == "full" and saved else base
    model = AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).float()
    if config["context_limit"] > model.config.max_position_embeddings:
        raise ValueError("Requested context exceeds model capacity")

    if mode == "lora":
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model

        targets = config["target_modules"]
        for target in targets:
            if not any(name.endswith("." + target) and isinstance(layer, torch.nn.Linear)
                       for name, layer in model.named_modules()):
                raise ValueError(f"Missing linear LoRA target: {target}")
        if saved is None:
            adapter = LoraConfig(
                r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["dropout"],
                target_modules=targets, bias="none", task_type=TaskType.CAUSAL_LM,
            )
            model = get_peft_model(model, adapter)
        else:
            model = PeftModel.from_pretrained(
                model, saved, local_files_only=True, is_trainable=training
            )
        if training:
            for name, param in model.named_parameters():
                if param.requires_grad != (".lora_A." in name or ".lora_B." in name):
                    raise RuntimeError(f"Unexpected LoRA trainability: {name}")
    if not training:
        model.requires_grad_(False)
    return model.to(config["device"]).train(training)


def _validate(rows):
    if not rows or any(not row["prefix"] for row in rows):
        raise ValueError("Need a nonempty batch of complete prompts")
    missing = sum(not row["target"] for row in rows)
    if missing:
        raise ValueError(f"{missing} QA examples with no supervised targets")


def training_batch(rows, pad_id, device="cpu"):
    """Right-pad and shift once. The final prompt position predicts the first answer."""
    _validate(rows)
    width = max(len(r["prefix"]) + len(r["target"]) - 1 for r in rows)
    inputs, labels, masks = [], [], []
    for row in rows:
        prefix, target = row["prefix"], row["target"]
        x = prefix + target[:-1]
        extra = width - len(x)
        inputs.append(x + [pad_id] * extra)
        labels.append([IGNORE] * (len(prefix) - 1) + target + [IGNORE] * extra)
        masks.append([1] * len(x) + [0] * extra)
    return tuple(torch.tensor(v, dtype=torch.long, device=device) for v in (inputs, labels, masks))


def _losses(model, rows):
    """Return per-position losses and the rectangular work including padding."""
    pad = model.config.pad_token_id
    x, y, mask = training_batch(rows, pad if pad is not None else 0, model.device)
    # Llama can project only the columns needed for response loss. The entire
    # prompt still participates in attention and gradients. Older HF versions
    # project every position and use the same labels.
    args = {}
    underlying = model.get_base_model() if hasattr(model, "peft_config") else model
    if "logits_to_keep" in inspect.signature(underlying.forward).parameters:
        positions = sorted({i for r in rows for i in range(
            len(r["prefix"]) - 1, len(r["prefix"]) - 1 + len(r["target"]))})
        idx = torch.tensor(positions, device=x.device)
        args["logits_to_keep"] = idx
        y = y.index_select(1, idx)
    logits = model(input_ids=x, attention_mask=mask, use_cache=False, **args).logits
    losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE,
                             reduction="none").reshape_as(y)
    return losses, x.numel()


def update(model, optimizer, rows, micro_batch, clip):
    """One effective batch, one token denominator, one clip and one AdamW step."""
    _validate(rows)
    targets = sum(len(r["target"]) for r in rows)
    optimizer.zero_grad(set_to_none=True)
    total, slots = 0.0, 0
    for start in range(0, len(rows), micro_batch):
        losses, size = _losses(model, rows[start:start + micro_batch])
        loss = losses.sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite QA training loss")
        (loss / targets).backward()
        total += float(loss.detach())
        slots += size
    params = [p for p in model.parameters() if p.requires_grad]
    norm = float(torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True))
    if hasattr(model, "peft_config"):
        if not norm or any(p.grad is None for p in params):
            raise RuntimeError("No gradient reaching LoRA factors")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("Gradient reached frozen parameters")
    optimizer.step()
    return {"nll": total / targets, "grad_norm": norm, "target_tokens": targets,
            "input_tokens": sum(len(r["prefix"]) - 1 for r in rows) + targets,
            "input_slots": slots}


def _counts(model):
    return {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters())}


def _rng(device):
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
            "mps": torch.mps.get_rng_state() if device == "mps" else None}


def _restore_rng(rng):
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    if rng["mps"] is not None:
        torch.mps.set_rng_state(rng["mps"])


@torch.inference_mode()
def _warmup(model, rows):
    """One untimed-for-throughput teacher-forced forward, without weight updates."""
    start = perf_counter()
    model.eval()
    _losses(model, rows[:1])
    _sync(model.device.type)
    return perf_counter() - start


def train(config, base: Path, rows, mode: str, lr: float, folder: Path, signature: str):
    """Resume an exact trial at its most recent committed optimizer update.

    Checkpoints hold all trainable weights (only the adapter in LoRA mode).
    Constant learning rate and FP32 need neither scheduler nor scaler state.
    """
    if folder.resolve().is_relative_to(base.resolve()):
        raise ValueError("Keep training output outside the verified base")
    if min(config[k] for k in ("micro_batch", "accumulation", "updates", "checkpoint_every")) < 1:
        raise ValueError("Positive batch, accumulation, updates and checkpoint interval required")
    if not (lr > 0 and math.isfinite(lr) and config["clip"] > 0):
        raise ValueError("Invalid learning rate or clip")
    _start(config, rows)
    device = config["device"]
    effective = config["micro_batch"] * config["accumulation"]
    identity = fingerprint([signature, config, mode, lr, [r["id"] for r in rows]])
    start = perf_counter()
    model = load_model(config, base, mode, training=True)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    groups = [
        {"params": [p for p in params.values() if p.ndim >= 2], "weight_decay": config["weight_decay"]},
        {"params": [p for p in params.values() if p.ndim < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr, foreach=False)
    _sync(device)
    load_seconds = perf_counter() - start
    warmup_seconds = _warmup(model, rows)
    model.train()
    sampler = torch.Generator().manual_seed(config["seed"] + 1)
    remaining, history = [], []
    recovery = folder / "recovery.pt"
    recovery_bytes = 0
    serialization_seconds = 0.0
    resume_seconds = 0.0

    if recovery.exists():
        start = perf_counter()
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["weights"].keys() != params.keys():
            raise ValueError("Incompatible QA recovery checkpoint")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(state["weights"][name])
        optimizer.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"])
        remaining, history = state["remaining"], state["history"]
        _restore_rng(state["rng"])
        serialization_seconds = state["serialization_seconds"]
        recovery_bytes = recovery.stat().st_size
        del state
        _sync(device)
        resume_seconds = perf_counter() - start
    resumed_at = len(history)

    for step in range(resumed_at + 1, config["updates"] + 1):
        start = perf_counter()
        while len(remaining) < effective:
            remaining.extend(torch.randperm(len(rows), generator=sampler).tolist())
        indices = remaining[:effective]
        del remaining[:effective]
        metric = update(model, optimizer, [rows[i] for i in indices],
                        config["micro_batch"], config["clip"])
        _sync(device)
        history.append({"update": step, **metric, "train_seconds": perf_counter() - start})
        if step < config["updates"] and step % config["checkpoint_every"] == 0:
            start = perf_counter()
            atomic_torch(recovery, {
                "identity": identity, "weights": {n: p.detach() for n, p in params.items()},
                "optimizer": optimizer.state_dict(), "history": history,
                "sampler": sampler.get_state(), "remaining": remaining, "rng": _rng(device),
                "serialization_seconds": serialization_seconds,
            })
            recovery_bytes = recovery.stat().st_size
            serialization_seconds += perf_counter() - start

    memory = _memory(device)
    start = perf_counter()
    dest = folder / "model"
    kwargs = {"save_embedding_layers": False} if mode == "lora" else {}
    model.save_pretrained(dest, safe_serialization=True, **kwargs)
    _sync(device)
    serialization_seconds += perf_counter() - start
    checkpoint_bytes = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    recovery.unlink(missing_ok=True)
    work = {k: sum(h[k] for h in history)
            for k in ("input_tokens", "target_tokens", "input_slots", "train_seconds")}
    return {
        **_counts(model), **work, "effective_batch": effective, "history": history,
        "updates": len(history), "examples": effective * len(history),
        "input_tokens_per_second": work["input_tokens"] / work["train_seconds"],
        "load_seconds": load_seconds, "warmup_seconds": warmup_seconds,
        "resumed_at": resumed_at, "resume_seconds": resume_seconds,
        "serialization_seconds": serialization_seconds, "checkpoint_bytes": checkpoint_bytes,
        "recovery_bytes": recovery_bytes, "memory": memory,
        "lora_modules": sum(hasattr(module, "lora_A") for module in model.modules()),
    }


def _generate(model, tokenizer, rows, max_new_tokens):
    """Left-pad only the generation prefixes and strip their common tensor width."""
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("QA generation requires an EOS token")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    width = max(len(r["prefix"]) for r in rows)
    ids, masks = [], []
    for row in rows:
        length = len(row["prefix"])
        ids.append([pad] * (width - length) + row["prefix"])
        masks.append([0] * (width - length) + [1] * length)
    sequences = model.generate(
        input_ids=torch.tensor(ids, device=model.device),
        attention_mask=torch.tensor(masks, device=model.device),
        max_new_tokens=max_new_tokens, num_beams=1, do_sample=False, use_cache=True,
        eos_token_id=eos, pad_token_id=pad,
    )
    records = []
    for tokens in sequences[:, width:].tolist():
        stopped = eos in tokens
        if stopped:
            tokens = tokens[:tokens.index(eos) + 1]
        text = tokenizer.decode(tokens[:-1] if stopped else tokens, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
        records.append({"prediction": text, "token_ids": tokens,
                        "termination": "eos" if stopped else "length"})
    return records


@torch.inference_mode()
def evaluate(config, base: Path, tokenizer, rows, mode: str, saved: Path | None = None):
    """Reload for scoring. Decode entire raw continuations, without consulting references."""
    if mode != "base" and not saved:
        raise ValueError("Require saved full model or adapter for evaluation")
    _start(config, rows, generation=True)
    device, size = config["device"], config["eval_batch"]
    if size < 1 or config["max_new_tokens"] < 1:
        raise ValueError("Positive evaluation batch and generation limit required")
    start = perf_counter()
    model = load_model(config, base, mode, saved)
    _sync(device)
    load_seconds = perf_counter() - start
    warmup_seconds = _warmup(model, rows)
    records = []
    start = perf_counter()
    for offset in range(0, len(rows), size):
        group = rows[offset:offset + size]
        losses, _ = _losses(model, group)
        for row, total in zip(group, losses.sum(dim=1).tolist(), strict=True):
            if not math.isfinite(total):
                raise FloatingPointError("Nonfinite QA evaluation loss")
            records.append({"id": row["id"], "nll_sum": total, "target_tokens": len(row["target"])})
    _sync(device)
    nll_seconds = perf_counter() - start
    start = perf_counter()
    for offset in range(0, len(rows), size):
        outputs = _generate(model, tokenizer, rows[offset:offset + size], config["max_new_tokens"])
        for record, output in zip(records[offset:offset + size], outputs, strict=True):
            record.update(output)
    _sync(device)
    generation_seconds = perf_counter() - start
    generated = sum(len(r["token_ids"]) for r in records)
    return records, {
        **_counts(model), "load_seconds": load_seconds, "warmup_seconds": warmup_seconds,
        "nll_seconds": nll_seconds, "generation_seconds": generation_seconds,
        "generated_tokens": generated, "generated_tokens_per_second": generated / generation_seconds,
        "memory": _memory(device),
    }
