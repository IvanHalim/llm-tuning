"""Decoding controls, task scoring, and measured eager inference throughput."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch

from .data import BOS, EOS, PAD, ByteTokenizer


@dataclass(frozen=True)
class DecodingConfig:
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    max_new_tokens: int = 32

    def __post_init__(self):
        if (not math.isfinite(self.temperature) or self.temperature < 0 or self.top_k < 0
                or not 0 < self.top_p <= 1 or self.max_new_tokens < 1):
            raise ValueError("Invalid decoding configuration")


def filtered_logits(logits, config: DecodingConfig):
    """Top-k then nucleus filtering. Keep the token that crosses the nucleus threshold."""
    values = logits.clone()
    if config.temperature == 0:
        return values
    values /= config.temperature
    if config.top_k:
        cutoff = values.topk(min(config.top_k, values.size(-1)), dim=-1).values[..., -1:]
        values = values.masked_fill(values < cutoff, -torch.inf)
    if config.top_p < 1:
        ordered, indices = values.sort(dim=-1, descending=True)
        cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
        remove = cumulative >= config.top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        ordered = ordered.masked_fill(remove, -torch.inf)
        values = torch.full_like(values, -torch.inf).scatter(-1, indices, ordered)
    return values


@torch.inference_mode()
def generate(model, prompt: str, config: DecodingConfig, *, seed=7, batch_size=1,
             stop_at_eos=True):
    """Returns token IDs, excluding prompt and EOS. Eager, no KV cache.

    All batch members share a prompt length (no padding/position ambiguity).
    Long contexts are cropped and positions reset at each step.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    prefix = [BOS] + ByteTokenizer().encode(prompt)
    ids = torch.tensor([prefix] * batch_size, dtype=torch.long, device=device)
    outputs = [[] for _ in range(batch_size)]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    was_training = model.training
    model.eval()
    try:
        for _ in range(config.max_new_tokens):
            logits = model(ids[:, -model.config.block_size:])[:, -1, :].clone()
            logits[:, [PAD, BOS]] = -torch.inf
            if not stop_at_eos:
                logits[:, EOS] = -torch.inf
            if config.temperature == 0:
                tokens = logits.argmax(dim=-1)
            else:
                probabilities = filtered_logits(logits, config).softmax(dim=-1)
                tokens = torch.multinomial(probabilities, 1, generator=rng).squeeze(-1)
            for i, token in enumerate(tokens.tolist()):
                if not finished[i] and token != EOS:
                    outputs[i].append(token)
            if stop_at_eos:
                finished |= tokens == EOS
            ids = torch.cat((ids, tokens[:, None]), dim=1)
            if bool(finished.all()):
                break
    finally:
        model.train(was_training)
    return outputs


def diversity(texts: list[str]) -> dict:
    # These are surface diagnostics, not semantic correctness or human preference.
    bigrams = [(a, b) for text in texts for a, b in zip(text.split(), text.split()[1:])]
    return {"distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else 0.0,
            "mean_characters": float(np.mean([len(s) for s in texts])) if texts else 0.0}


def greedy_action_score(model, records):
    """One fixed decode per prompt. EOS within the fixed budget is part of success."""
    cfg = DecodingConfig(temperature=0, max_new_tokens=32)
    tokenizer = ByteTokenizer()
    correct = 0
    for record in records:
        ids = generate(model, record["prompt"], cfg)[0]
        correct += len(ids) < cfg.max_new_tokens and ids == tokenizer.encode(record["response"])
    return {"exact_match": correct / len(records), "correct_actions": correct,
            "prompts": len(records), "max_new_tokens": cfg.max_new_tokens}


def score_decoding(model, validation_records, configs, *, seeds=(7, 13), limit=12):
    if not seeds or limit < 1:
        raise ValueError("Provide seeds and a positive example limit")
    rows = []
    tokenizer = ByteTokenizer()
    records = validation_records[:limit]
    if not records or any("prompt" not in r or "response" not in r for r in records):
        raise ValueError("Decoding scoring requires prompt/response validation records")
    for config in configs:
        outputs, matches = [], []
        for seed in seeds:
            for record in records:
                text = tokenizer.decode(generate(model, record["prompt"], config, seed=seed)[0])
                outputs.append(text)
                matches.append(text.strip().casefold() == record["response"].strip().casefold())
        rows.append({"config": asdict(config), "exact_match": float(np.mean(matches)),
                     "samples": len(outputs), **diversity(outputs), "outputs": outputs})
    return rows


def benchmark(model, *, batch_sizes=(1, 4), lengths=(16, 32), repeats=5, warmup=1,
              prompt="The device ", seed=7):
    if repeats < 1 or warmup < 0 or not batch_sizes or not lengths:
        raise ValueError("Invalid benchmark repetitions or settings")
    device = next(model.parameters()).device
    rows = []
    for batch in batch_sizes:
        for length in lengths:
            cfg = DecodingConfig(temperature=0, max_new_tokens=length)
            times = []
            for repeat in range(warmup + repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = generate(model, prompt, cfg, seed=seed, batch_size=batch, stop_at_eos=False)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert all(len(ids) == length for ids in result)
                if repeat >= warmup:
                    times.append(elapsed)
            median = float(np.median(times))
            rows.append({"batch_size": batch, "new_tokens_per_sequence": length, "repeats": repeats,
                         "median_seconds": median, "p95_seconds": float(np.percentile(times, 95)),
                         "tokens_per_second": batch * length / median,
                         "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                         "device": str(device), "implementation": "eager, full-context recomputation; no KV cache"})
    return rows


def pareto_front(rows, *, loss_key, cost_key):
    """Nondominated rows when both objectives are minimized; ties are retained."""
    return [r for r in rows if not any(
        other[loss_key] <= r[loss_key] and other[cost_key] <= r[cost_key]
        and (other[loss_key] < r[loss_key] or other[cost_key] < r[cost_key])
        for other in rows)]
