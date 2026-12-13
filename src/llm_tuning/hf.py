"""Optional local Hugging Face causal-LM full/LoRA fine-tuning and serial hyperparameter search.

No model download or remote code execution is performed. Supply an existing local
model/tokenizer directory. This single-device adapter intentionally avoids Trainer,
distributed execution, quantization, and model-specific chat template assumptions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import Corpus, IGNORE
from .search import budgets, run_search
from .space import SearchSpace
from .utils import atomic_json, atomic_torch, environment, file_sha256, fingerprint, trial_attempt


@dataclass
class HFConfig:
    model_path: str
    corpus_path: str | None = None
    mode: str = "lora"
    method: str = "bayes"
    trials: int = 6
    steps: int = 40
    batch_size: int = 2
    block_size: int = 64
    learning_rate_low: float = 1e-5
    learning_rate_high: float = 1e-3
    ranks: tuple = (2, 4, 8)
    target_modules: str | list[str] = "all-linear"
    seed: int = 42
    device: str = "cpu"
    search_seed: int | None = None
    min_steps: int | None = None
    eta: int = 3
    grid_points: int = 3
    task: str = "instructions"

    def __post_init__(self):
        if self.mode not in {"full", "lora"} or self.method not in {
                "grid", "random", "bayes", "tpe", "optuna", "successive-halving", "hyperband"}:
            raise ValueError("Unsupported HF mode or method. PBT requires the tiny backend.")
        budgets(self.first_budget, self.steps, self.eta)
        if self.grid_points < 2:
            raise ValueError("grid_points must be at least two")
        if min(self.trials, self.steps, self.batch_size) < 1 or self.block_size < 2:
            raise ValueError("Invalid training budget")
        if not 0 < self.learning_rate_low < self.learning_rate_high:
            raise ValueError("Invalid learning-rate bounds")
        if not self.ranks or min(self.ranks) < 1:
            raise ValueError("LoRA ranks must be positive")
        if not Path(self.model_path).is_dir():
            raise ValueError("model_path must be an existing local pretrained model directory")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("Use cpu or cuda")


    @property
    def first_budget(self):
        return min(10, self.steps) if self.min_steps is None else self.min_steps


def hf_blocks(records, tokenizer, block_size):
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define an EOS token")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    xs, ys, masks = [], [], []
    for record in records:
        prompt = tokenizer.encode(record.get("prompt", ""), add_special_tokens=False)
        response = tokenizer.encode(record.get("text", record.get("response", "")), add_special_tokens=False)
        seq = [bos] + prompt + response + [tokenizer.eos_token_id]
        labels = seq[1:]
        labels[:len(prompt)] = [IGNORE] * len(prompt)
        for start in range(0, len(labels), block_size):
            y = labels[start:start + block_size]
            if all(v == IGNORE for v in y):
                continue
            x = seq[start:start + len(y)]
            xs.append(x + [pad] * (block_size - len(x)))
            ys.append(y + [IGNORE] * (block_size - len(y)))
            masks.append([1] * len(y) + [0] * (block_size - len(y)))
    if not xs:
        raise ValueError("No targets after tokenization")
    return tuple(torch.tensor(v, dtype=torch.long) for v in (xs, ys, masks))


@torch.inference_mode()
def hf_evaluate(model, blocks, device="cpu", batch_size=8):
    model.eval()
    total, count = 0.0, 0
    x, y, mask = blocks
    for start in range(0, len(x), batch_size):
        yy = y[start:start + batch_size].to(device)
        logits = model(input_ids=x[start:start + batch_size].to(device),
                       attention_mask=mask[start:start + batch_size].to(device), use_cache=False).logits
        total += float(F.cross_entropy(logits.flatten(0, 1), yy.flatten(),
                                       ignore_index=IGNORE, reduction="sum"))
        count += int((yy != IGNORE).sum())
    nll = total / count
    if not math.isfinite(nll):
        raise FloatingPointError("Nonfinite HF evaluation loss")
    return {"nll": nll, "perplexity": math.exp(nll) if nll < 700 else None, "target_tokens": count}


def _load_trial_model(config, params, saved=None, *, training=True):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    source = saved if saved is not None and config.mode == "full" else config.model_path
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    context = getattr(model.config, "max_position_embeddings", None)
    if context and config.block_size > context:
        raise ValueError("block_size exceeds pretrained model context")
    if config.mode == "lora":
        if saved is None:
            rank = params["lora_rank"]
            adapter = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=config.target_modules,
                                 lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM)
            model = get_peft_model(model, adapter)
        else:
            model = PeftModel.from_pretrained(model, saved, local_files_only=True, is_trainable=training)
    return model.to(config.device).train(training)


def _train_rung(config, output, trial_id, params, budget, previous, train, validation, tokenizer):
    folder = output / "trials" / trial_id
    torch.manual_seed(config.seed)
    model = _load_trial_model(config, params, output / previous["model"] if previous else None)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=params["learning_rate"])
    rng = torch.Generator().manual_seed(config.seed + 1)
    before = previous["budget"] if previous else 0
    if previous:
        state = torch.load(output / previous["state"], map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["sampler_rng"])
        torch.set_rng_state(state["torch_rng"])
        if config.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    added_tokens = 0
    start = time.perf_counter()
    for _ in range(before, budget):
        idx = torch.randint(len(train[0]), (config.batch_size,), generator=rng)
        x, y, mask = [v[idx].to(config.device) for v in train]
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite HF training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        added_tokens += int((y != IGNORE).sum())
    if config.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    # Each rung has immutable files. Its metric is the commit record; a partial
    # save can be overwritten on retry without invalidating the preceding rung.
    dest = folder if budget == config.steps else folder / f"rung-{budget}"
    state_path = None
    if budget < config.steps:
        state_path = str((dest / "state.pt").relative_to(output))
        atomic_torch(output / state_path, {"optimizer": optimizer.state_dict(), "sampler_rng": rng.get_state(),
                     "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if config.device == "cuda" else []})
    metric = hf_evaluate(model, validation, config.device)
    model.save_pretrained(dest / "model", safe_serialization=True)
    tokenizer.save_pretrained(dest / "model")
    return {"trial_id": trial_id, "params": params, "budget": budget, "status": "completed",
            "validation_nll": metric["nll"], "validation_perplexity": metric["perplexity"],
            "validation_tokens": metric["target_tokens"], "added_steps": budget - before,
            "added_input_slots": (budget - before) * config.batch_size * config.block_size,
            "added_target_tokens": added_tokens, "added_train_seconds": elapsed,
            "train_seconds": elapsed + (previous["train_seconds"] if previous else 0),
            "target_tokens": added_tokens + (previous["target_tokens"] if previous else 0),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model": str((dest / "model").relative_to(output)), "state": state_path}


def run_hf(config: HFConfig, output, *, finalize=False):
    try:
        from transformers import AutoTokenizer
        import peft  # noqa: F401
    except ImportError as error:
        raise RuntimeError('Install optional support: pip install -e ".[hf]"') from error
    output = Path(output)
    if output.resolve().is_relative_to(Path(config.model_path).resolve()):
        raise ValueError("Save HF study results outside the source model directory")
    output.mkdir(parents=True, exist_ok=True)
    corpus = Corpus.load(config.corpus_path, task=config.task)
    base = Path(config.model_path)
    model_hashes = {str(p.relative_to(base)): file_sha256(p) for p in sorted(base.rglob("*")) if p.is_file()}
    env = environment()
    spec = {"config": asdict(config), "corpus": corpus.digest, "model": model_hashes,
            "implementation": fingerprint({p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")}),
            "versions": {k: env["packages"].get(k) for k in ("torch", "numpy", "scipy", "transformers", "peft",
                                                             "tokenizers", "accelerate", "optuna")}}
    signature = fingerprint(spec)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["signature"] != signature:
            raise ValueError("Output belongs to another HF study")
    else:
        atomic_json(manifest, {"signature": signature, "config": asdict(config), "corpus_digest": corpus.digest,
                               "base_files": model_hashes, "environment": env, "split_protocol": corpus.protocol,
                               "implementation_digest": spec["implementation"],
                               "base_training_provenance": "External base, pretraining exposure unverified"})
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    train = hf_blocks(corpus.splits["train"], tokenizer, config.block_size)
    validation = hf_blocks(corpus.splits["validation"], tokenizer, config.block_size)
    dimensions = {"learning_rate": {"kind": "float", "low": config.learning_rate_low,
                                    "high": config.learning_rate_high, "log": True}}
    if config.mode == "lora":
        dimensions["lora_rank"] = {"kind": "categorical", "choices": config.ranks}
    space = SearchSpace.from_dict(dimensions)
    events, latest = [], {}

    def objective(trial_id, params, budget):
        folder = output / "trials" / trial_id
        result_file = folder / f"metrics-{budget}.json"
        if result_file.exists():
            row = json.loads(result_file.read_text())
            if (row["params"], row["budget"]) != (params, budget):
                raise ValueError("HF search replay diverged")
        else:
            with trial_attempt(folder, trial_id, params, budget):
                start = time.perf_counter()
                row = _train_rung(config, output, trial_id, params, budget, latest.get(trial_id),
                                  train, validation, tokenizer)
                row["evaluation_and_run_seconds"] = time.perf_counter() - start
                if budget == config.steps:
                    atomic_json(folder / "metrics.json", row)
                atomic_json(result_file, row)
        events.append(row)
        latest[trial_id] = row
        return row["validation_nll"]

    run_search(config.method, space, objective, trials=config.trials, max_steps=config.steps,
               min_steps=config.first_budget, eta=config.eta, grid_points=config.grid_points,
               seed=config.seed if config.search_seed is None else config.search_seed)
    best = min((e for e in events if e["budget"] == config.steps), key=lambda e: (e["validation_nll"], e["trial_id"]))
    summary = {"best": best, "events": events, "mode": config.mode, "method": config.method, "model": best["model"],
               "optimizer_updates": sum(e["added_steps"] for e in events), "trials": len(latest),
               "target_tokens": sum(e["added_target_tokens"] for e in events),
               "input_slots": sum(e["added_input_slots"] for e in events),
               "train_seconds": sum(e["added_train_seconds"] for e in events),
               "selection": "lowest full-budget validation NLL", "test_used": False, "signature": signature}
    atomic_json(output / "events.json", events)
    atomic_json(output / "summary.json", summary)
    from .report import write_report
    write_report(output)
    if finalize:
        test_file = output / "final-test.json"
        if not test_file.exists():
            model = _load_trial_model(config, best["params"], output / best["model"], training=False)
            metric = hf_evaluate(model, hf_blocks(corpus.splits["test"], tokenizer, config.block_size), config.device)
            atomic_json(test_file, {"selected_trial": best["trial_id"], **metric,
                                    "note": "Token NLL on one fixed test split for the saved winner."})
        summary["final_test"] = json.loads(test_file.read_text())
    return summary
