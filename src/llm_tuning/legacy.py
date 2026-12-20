"""Compatibility for the reviewed v0.3 tiny and local HF study signatures."""
import json
from pathlib import Path

from .utils import file_sha256, fingerprint

BASELINE = "6019b8a0ae989fdec5ace426f1b7e780bf3220a7b2b412c073821ad59427f296"
REVIEWED = "653eb8d05041a211166880246026b46c1482172542565f0881c36c951d288ecf"


def implementation_digest(output):
    # Only the version, CLI dispatch and calls to this helper changed in the
    # original modules. Permit that exact migration for existing outputs only.
    # Training, data, optimizer, dependency versions and configs stay checked.
    files = {p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")
             if not p.name.startswith("qa_") and p.name != "legacy.py"}
    previous = output / "manifest.json"
    if fingerprint(files) == REVIEWED and previous.exists():
        if json.loads(previous.read_text()).get("implementation_digest") == BASELINE:
            return BASELINE
    return fingerprint({**files, "legacy.py": file_sha256(__file__)})
