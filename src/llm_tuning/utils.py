"""Stable identities, atomic writes, and reproducibility metadata."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile

import torch


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_torch(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".pt")
    os.close(fd)
    try:
        # A file handle keeps PyTorch's ZIP root name stable; temporary filenames
        # must not make otherwise identical checkpoint bytes differ.
        with open(name, "wb") as stream:
            torch.save(value, stream)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def environment() -> dict:
    packages = {}
    for package in ("llm-tuning", "torch", "numpy", "scipy", "optuna", "transformers", "peft", "tokenizers", "accelerate"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "packages": packages,
            "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available()}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def trial_attempt(folder, trial_id, params, budget):
    """An abrupt exit leaves 'running'. Only the metrics file commits a result."""
    details = {"trial_id": trial_id, "params": params, "budget": budget}
    status = Path(folder) / "status.json"
    failure = Path(folder) / "failure.json"
    atomic_json(status, {**details, "status": "running"})
    try:
        yield
    except (Exception, KeyboardInterrupt) as error:
        row = {**details, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
               "error_type": type(error).__name__, "message": str(error)}
        atomic_json(failure, row)
        atomic_json(status, row)
        raise
    else:
        atomic_json(status, {**details, "status": "completed"})
        failure.unlink(missing_ok=True)
