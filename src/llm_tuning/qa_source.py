"""The one online operation for QA. Every consumer checks the same pinned bytes."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import tempfile
from urllib.request import urlopen

from .utils import atomic_json, file_sha256

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MODEL_HOME = f"https://huggingface.co/{MODEL}"
DATA_HOME = "https://rajpurkar.github.io/SQuAD-explorer/"
HASHES = {
    "model/model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "model/config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "model/generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "model/tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model/tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "model/special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "model/README.md": "4f97533ad95b1b2fea15fbc075c01b94578ebdd7c8138888fa43fa3abd530dc4",
    "train-v1.1.json": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "dev-v1.1.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
}


def url(name):
    if name.startswith("model/"):
        return f"{MODEL_HOME}/resolve/{REVISION}/{Path(name).name}"
    return f"{DATA_HOME}dataset/{name}"


def verify(source):
    """Reject unpinned tokenizer overrides, missing files and altered weights."""
    model = source / "model"
    if {f"model/{p.name}" for p in model.iterdir()} != {k for k in HASHES if k.startswith("model/")}:
        raise ValueError("Unexpected or missing model files")
    for name, digest in HASHES.items():
        path = source / name
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"Source SHA-256 mismatch for {name}")


def acquire(source: Path):
    for name, digest in HASHES.items():
        path = source / name
        if path.exists():
            continue  # Existing bytes are checked below, never overwritten.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=source) as directory:
            partial = Path(directory) / "download"
            with urlopen(url(name), timeout=180) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if file_sha256(partial) != digest:
                raise ValueError(f"Download SHA-256 mismatch for {name}")
            partial.replace(path)
    verify(source)
    provenance = {
        "model": MODEL, "revision": REVISION, "model_license": "Apache-2.0",
        "dataset": "SQuAD 1.1, Rajpurkar, Zhang, Lopyrev & Liang (2016)",
        "dataset_license": "CC-BY-SA-4.0",
        "retrieved_or_verified_utc": datetime.now(timezone.utc).date().isoformat(),
        "files": {n: {"url": url(n), "sha256": h} for n, h in HASHES.items()},
    }
    card = source / "sources.json"
    if card.exists():
        return read_source(source)
    atomic_json(card, provenance)
    return provenance


def read_source(source: Path):
    card = json.loads((source / "sources.json").read_text())
    if (card["revision"] != REVISION or card["model"] != MODEL
            or card["files"] != {n: {"url": url(n), "sha256": h} for n, h in HASHES.items()}):
        raise ValueError("Incompatible QA source manifest")
    return card


def tokenizer(source: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        source / "model", local_files_only=True, trust_remote_code=False
    )
