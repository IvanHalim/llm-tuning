"""Optional local Hugging Face causal-LM full/LoRA fine-tuning and GP/random search.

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
from .search import run_search
from .space import SearchSpace
from .utils import atomic_json, environment, file_sha256, fingerprint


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

    def __post_init__(self):
        if self.mode not in {"full", "lora"} or self.method not in {"random", "bayes"}:
            raise ValueError("HF adapter supports full/lora and random/bayes")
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


def run_hf(config: HFConfig, output, *, finalize=False):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    except ImportError as error:
        raise RuntimeError('Install optional support: pip install -e ".[hf]"') from error
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    corpus = Corpus.load(config.corpus_path, task="instructions")
    # Detect changed model bytes, not only a reused directory name.
    paths = sorted(p for p in Path(config.model_path).rglob("*") if p.is_file())
    model_hashes = {str(p.relative_to(config.model_path)): file_sha256(p) for p in paths}
    signature = fingerprint({"config": asdict(config), "corpus": corpus.digest, "model": model_hashes})
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["signature"] != signature:
        raise ValueError("Output belongs to another HF study")
    atomic_json(manifest, {"signature": signature, "config": asdict(config),
                           "base_files": model_hashes, "environment": environment()})
    tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=True, trust_remote_code=False)
    train = hf_blocks(corpus.splits["train"], tokenizer, config.block_size)
    validation = hf_blocks(corpus.splits["validation"], tokenizer, config.block_size)
    spec = {"learning_rate": {"kind": "float", "low": config.learning_rate_low,
                              "high": config.learning_rate_high, "log": True}}
    if config.mode == "lora":
        spec["lora_rank"] = {"kind": "categorical", "choices": config.ranks}
    space = SearchSpace.from_dict(spec)
    events = []
    def objective(trial_id, params, budget):
        folder = output / "trials" / trial_id
        result_file = folder / "metrics.json"
        if result_file.exists():
            row = json.loads(result_file.read_text())
            if row["params"] != params:
                raise ValueError("HF search replay diverged")
            events.append(row)
            return row["validation_nll"]
        torch.manual_seed(config.seed)
        model = AutoModelForCausalLM.from_pretrained(config.model_path, local_files_only=True,
                                                    trust_remote_code=False)
        max_positions = getattr(model.config, "max_position_embeddings", None)
        if max_positions and config.block_size > max_positions:
            raise ValueError("block_size exceeds pretrained model context")
        if config.mode == "lora":
            rank = params["lora_rank"]
            adapter = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=config.target_modules,
                                 lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM)
            model = get_peft_model(model, adapter)
        model.to(config.device).train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=params["learning_rate"])
        rng = torch.Generator().manual_seed(config.seed + 1)
        target_tokens = 0
        start = time.perf_counter()
        for _ in range(budget):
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
            target_tokens += int((y != IGNORE).sum())
        if config.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        metric = hf_evaluate(model, validation, config.device)
        row = {"trial_id": trial_id, "params": params, "budget": budget,
               "validation_nll": metric["nll"], "validation_perplexity": metric["perplexity"],
               "train_seconds": elapsed, "target_tokens": target_tokens,
               "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        model.save_pretrained(folder / "model", safe_serialization=True)
        tokenizer.save_pretrained(folder / "model")
        atomic_json(result_file, row)
        events.append(row)
        return metric["nll"]
    run_search(config.method, space, objective, trials=config.trials, max_steps=config.steps,
               min_steps=config.steps, seed=config.seed)
    best = min(events, key=lambda e: (e["validation_nll"], e["trial_id"]))
    summary = {"best": best, "events": events, "mode": config.mode,
               "model": str(Path("trials") / best["trial_id"] / "model"),
               "test_used": False, "signature": signature}
    atomic_json(output / "summary.json", summary)
    if finalize:
        test_file = output / "final-test.json"
        if not test_file.exists():
            path = output / summary["model"]
            if config.mode == "lora":
                model = AutoModelForCausalLM.from_pretrained(config.model_path, local_files_only=True,
                                                            trust_remote_code=False)
                model = PeftModel.from_pretrained(model, path, local_files_only=True)
            else:
                model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            model.to(config.device)
            metric = hf_evaluate(model, hf_blocks(corpus.splits["test"], tokenizer, config.block_size), config.device)
            atomic_json(test_file, {"selected_trial": best["trial_id"], **metric,
                                    "note": "One selected checkpoint, no multi-seed confirmation."})
        summary["final_test"] = json.loads(test_file.read_text())
    return summary
