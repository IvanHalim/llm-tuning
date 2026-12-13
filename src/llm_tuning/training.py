"""Token-weighted training and resumable model/optimizer/RNG checkpoints."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import Corpus, IGNORE, TokenBlocks, tokenize_records
from .model import ModelConfig, TinyDecoder, inject_lora, parameter_counts
from .utils import atomic_torch, fingerprint


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 0.003
    weight_decay: float = 0.01
    batch_size: int = 8
    accumulation_steps: int = 1
    warmup_fraction: float = 0.1
    max_steps: int = 60
    clip_norm: float = 1.0
    seed: int = 42
    device: str = "cpu"
    mode: str = "full"
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0
    optimizer: str = "adamw"

    def __post_init__(self):
        if (not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not math.isfinite(self.weight_decay) or self.weight_decay < 0):
            raise ValueError("Invalid optimizer settings")
        if min(self.batch_size, self.accumulation_steps, self.max_steps, self.lora_rank) < 1:
            raise ValueError("Batch, accumulation, budget, rank must be positive")
        if not 0 <= self.warmup_fraction < 1 or self.clip_norm <= 0:
            raise ValueError("Invalid warmup/gradient clipping")
        if self.mode not in {"full", "lora"}:
            raise ValueError("mode must be full or lora")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("Supported devices: cpu, cuda")
        if self.optimizer not in {"adamw", "scratch-adamw"}:
            raise ValueError("optimizer must be adamw or scratch-adamw")


def learning_rate_at(cfg: TrainConfig, step: int) -> float:
    """step is zero-based; all partial-budget runs share the final training horizon."""
    warmup = int(cfg.max_steps * cfg.warmup_fraction)
    if step < warmup:
        return cfg.learning_rate * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.max_steps - warmup - 1)
    return cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.inference_mode()
def evaluate(model, blocks: TokenBlocks, *, batch_size: int = 32, device: str = "cpu") -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    try:
        for start in range(0, len(blocks), batch_size):
            x = blocks.x[start:start + batch_size].to(device)
            y = blocks.y[start:start + batch_size].to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   reduction="sum", ignore_index=IGNORE)
            total_loss += float(loss)
            total_tokens += int((y != IGNORE).sum())
    finally:
        model.train(was_training)
    nll = total_loss / total_tokens
    if not math.isfinite(nll):
        raise FloatingPointError("Nonfinite evaluation loss")
    return {"nll": nll, "perplexity": math.exp(nll) if nll < 700 else None,
            "target_tokens": total_tokens}


class Trainer:
    """One serial worker. Global torch RNG is swapped per worker; not thread-safe."""
    def __init__(self, corpus: Corpus, model_config: ModelConfig, config: TrainConfig,
                 *, base_checkpoint: str | Path | None = None):
        self.corpus, self.model_config, self.config = corpus, model_config, config
        if config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        torch.manual_seed(config.seed)
        if config.device == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        self.model = TinyDecoder(model_config)
        self.base_digest = None
        if base_checkpoint:
            from .utils import file_sha256
            raw = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
            if corpus.protocol and raw.get("split_protocol") != corpus.protocol:
                raise ValueError("Base checkpoint lacks matching cross-stage split provenance. "
                                 "Retrain the base using the bundled language corpus.")
            base_model = raw["model_config"]
            # Dropout can be tuned; tensor dimensions cannot change on transfer.
            if {k: v for k, v in base_model.items() if k != "dropout"} != {
                    k: v for k, v in asdict(model_config).items() if k != "dropout"}:
                raise ValueError("Base checkpoint architecture differs from requested model")
            if raw.get("train_config", {}).get("mode", "full") != "full":
                raise ValueError("Start adaptation from a full-model checkpoint")
            self.model.load_state_dict(raw["model"])
            self.base_digest = file_sha256(base_checkpoint)
        if config.mode == "lora":
            if base_checkpoint is None:
                raise ValueError("LoRA requires a pretrained base checkpoint")
            inject_lora(self.model, config.lora_rank, config.lora_alpha, config.lora_dropout)
        self.model.to(config.device)
        from .optimizers import ScratchAdamW
        optimizer_class = ScratchAdamW if config.optimizer == "scratch-adamw" else torch.optim.AdamW
        self.optimizer = optimizer_class((p for p in self.model.parameters() if p.requires_grad),
                                          lr=config.learning_rate, weight_decay=config.weight_decay)
        self.train_data = tokenize_records(corpus.splits["train"], model_config.block_size)
        self.validation_data = tokenize_records(corpus.splits["validation"], model_config.block_size)
        self.sampler = torch.Generator().manual_seed(config.seed + 1)
        self.rng = torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state_all() if config.device == "cuda" else []
        self.step, self.target_tokens, self.input_slots = 0, 0, 0
        self.train_seconds = 0.0
        self.history = []

    @property
    def signature(self):
        return fingerprint({"corpus": self.corpus.digest, "protocol": self.corpus.protocol,
                            "model": asdict(self.model_config),
                            "train": asdict(self.config), "base": self.base_digest})

    def snapshot(self) -> dict:
        return {"format_version": 2, "signature": self.signature, "corpus_digest": self.corpus.digest,
                "split_protocol": self.corpus.protocol,
                "model_config": asdict(self.model_config), "train_config": asdict(self.config),
                "base_digest": self.base_digest, "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(), "step": self.step,
                "target_tokens": self.target_tokens, "input_slots": self.input_slots,
                "train_seconds": self.train_seconds, "history": self.history,
                "sampler_rng": self.sampler.get_state(), "torch_rng": self.rng,
                "cuda_rng": self.cuda_rng}

    def save(self, path):
        atomic_torch(path, self.snapshot())

    def restore(self, path):
        raw = torch.load(path, map_location=self.config.device, weights_only=True)
        if raw["signature"] != self.signature:
            raise ValueError("Checkpoint configuration, base model, or corpus changed")
        self.model.load_state_dict(raw["model"])
        self.optimizer.load_state_dict(raw["optimizer"])
        self.step, self.target_tokens = raw["step"], raw["target_tokens"]
        self.input_slots, self.train_seconds = raw["input_slots"], raw["train_seconds"]
        self.history = raw["history"]
        self.sampler.set_state(raw["sampler_rng"].cpu())
        self.rng = raw["torch_rng"].cpu()
        self.cuda_rng = [s.cpu() for s in raw["cuda_rng"]]

    def train_to(self, target_steps: int, *, checkpoint: str | Path | None = None,
                 save_every: int = 10) -> dict:
        if not self.step <= target_steps <= self.config.max_steps:
            raise ValueError("Budget must be cumulative, nondecreasing, and <= max_steps")
        if save_every < 1:
            raise ValueError("save_every must be positive")
        torch.set_rng_state(self.rng)
        if self.cuda_rng:
            torch.cuda.set_rng_state_all(self.cuda_rng)
        self.model.train()
        initial_step = self.step
        while self.step < target_steps:
            start = time.perf_counter()
            batches = []
            for _ in range(self.config.accumulation_steps):
                idx = torch.randint(len(self.train_data), (self.config.batch_size,), generator=self.sampler)
                batches.append((self.train_data.x[idx].to(self.config.device),
                                self.train_data.y[idx].to(self.config.device)))
            denominator = sum(int((y != IGNORE).sum()) for _, y in batches)
            self.optimizer.zero_grad(set_to_none=True)
            lr = learning_rate_at(self.config, self.step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            loss_sum = 0.0
            for x, y in batches:
                logits = self.model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                       ignore_index=IGNORE, reduction="sum")
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                (loss / denominator).backward()
                loss_sum += float(loss.detach())
                self.input_slots += x.numel()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip_norm,
                                           error_if_nonfinite=True)
            self.optimizer.step()
            if self.config.device == "cuda":
                torch.cuda.synchronize()
            self.step += 1
            self.target_tokens += denominator
            self.train_seconds += time.perf_counter() - start
            self.history.append({"step": self.step, "train_nll": loss_sum / denominator,
                                 "learning_rate": lr})
            self.rng = torch.get_rng_state()
            self.cuda_rng = torch.cuda.get_rng_state_all() if self.config.device == "cuda" else []
            if checkpoint and self.step % save_every == 0:
                self.save(checkpoint)
        if checkpoint and (self.step != initial_step or not Path(checkpoint).exists()):
            self.save(checkpoint)
        metrics = evaluate(self.model, self.validation_data, device=self.config.device)
        return {"validation_nll": metrics["nll"], "validation_perplexity": metrics["perplexity"],
                "validation_tokens": metrics["target_tokens"], "step": self.step,
                "train_seconds": self.train_seconds, "target_tokens": self.target_tokens,
                "input_slots": self.input_slots, **parameter_counts(self.model)}

    def evaluate_test(self) -> dict:
        """Call only after selecting/fixing the configuration on validation."""
        data = tokenize_records(self.corpus.splits["test"], self.model_config.block_size)
        metrics = evaluate(self.model, data, device=self.config.device)
        if all("response" in row for row in self.corpus.splits["test"]):
            from .inference import greedy_action_score
            metrics.update(greedy_action_score(self.model, self.corpus.splits["test"]))
        return metrics


def load_model(path: str | Path, device: str = "cpu") -> TinyDecoder:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyDecoder(ModelConfig(**raw["model_config"]))
    cfg = TrainConfig(**raw["train_config"])
    if cfg.mode == "lora":
        inject_lora(model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
    model.load_state_dict(raw["model"])
    return model.to(device).eval()
