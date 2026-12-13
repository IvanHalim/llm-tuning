"""Document splits and byte tokenization; no vocabulary is fitted on evaluation text."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path
import unicodedata

import torch

from .utils import fingerprint
from .fixtures import PROTOCOL, check_partition

PAD, BOS, EOS, VOCAB_SIZE = 0, 1, 2, 259
IGNORE = -100


class ByteTokenizer:
    vocab_size = VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        return [b + 3 for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return bytes(int(i) - 3 for i in ids if 3 <= int(i) < VOCAB_SIZE).decode(
            "utf-8", errors="replace")


def _canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


@dataclass
class Corpus:
    """Explicit document splits. Duplicate texts/prompts across splits are rejected."""
    splits: dict[str, list[dict]]
    description: str = "User supplied corpus"
    protocol: str | None = None

    def __post_init__(self):
        if set(self.splits) != {"train", "validation", "test"}:
            raise ValueError("Provide exactly train, validation, and test splits")
        seen: dict[str, str] = {}
        for split, records in self.splits.items():
            if not records:
                raise ValueError(f"Empty {split} split")
            local = set()
            for record in records:
                if set(record) == {"text"}:
                    parts = [record["text"]]
                    kind = "text"
                elif set(record) == {"prompt", "response"}:
                    parts = [record["prompt"], record["response"]]
                    kind = "prompt"
                else:
                    raise ValueError("Each record needs text OR prompt and response; no other keys")
                if any(not isinstance(p, str) or not p.strip() for p in parts):
                    raise ValueError("Document fields must be nonempty strings")
                key = kind + ":" + _canonical(parts[0])
                if key in local or key in seen:
                    raise ValueError(f"Duplicate document/prompt in {split}; first seen in {seen.get(key, split)}")
                local.add(key)
                seen[key] = split
        if self.protocol is not None:
            if self.protocol != PROTOCOL:
                raise ValueError(f"Unknown split protocol {self.protocol!r}")
            check_partition(self.splits)

    @property
    def digest(self):
        return fingerprint(self.splits)

    @classmethod
    def load(cls, path: str | Path | None = None, *, task: str = "language"):
        if path is None:
            if task not in {"language", "instructions"}:
                raise ValueError("Unknown bundled task")
            raw = files("llm_tuning").joinpath(f"resources/{task}.json").read_text()
        else:
            raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)
        return cls(data["splits"], data.get("description", "User supplied corpus"), data.get("protocol"))


@dataclass
class TokenBlocks:
    x: torch.Tensor
    y: torch.Tensor

    @property
    def tokens(self):
        return int((self.y != IGNORE).sum())

    def __len__(self):
        return len(self.x)


def tokenize_records(records: list[dict], block_size: int) -> TokenBlocks:
    """Right-pad each document's nonoverlapping chunks; never join documents or splits.

    SFT prompt positions are masked in labels. The first response byte remains a target.
    A chunk can use its preceding byte as input, so each target is counted exactly once.
    """
    if block_size < 2:
        raise ValueError("block_size must be >= 2")
    tokenizer = ByteTokenizer()
    inputs, targets = [], []
    for record in records:
        prompt = tokenizer.encode(record.get("prompt", ""))
        body = tokenizer.encode(record.get("text", record.get("response", "")))
        seq = [BOS] + prompt + body + [EOS]
        labels = seq[1:]
        if prompt:
            labels[:len(prompt)] = [IGNORE] * len(prompt)
        for start in range(0, len(labels), block_size):
            x, y = seq[start:start + block_size], labels[start:start + block_size]
            # x and y have equal length, excluding the final EOS from inputs.
            x = x[:len(y)]
            if all(t == IGNORE for t in y):
                continue
            inputs.append(x + [PAD] * (block_size - len(x)))
            targets.append(y + [IGNORE] * (block_size - len(y)))
    if not inputs:
        raise ValueError("No training targets after tokenization")
    return TokenBlocks(torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long))
