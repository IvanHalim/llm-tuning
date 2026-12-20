"""Write a portable source/evidence ZIP and verify every member against its manifest."""
import argparse
import hashlib
from pathlib import Path
import zipfile

from export_qa import verify

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (".gitattributes", ".gitignore", "README.md", "LICENSE", "CHANGELOG.md", "VALIDATION.md",
              "IMPROVEMENT_REPORT.md", "pyproject.toml", "MANIFEST.in", "requirements-tested.txt")
PROJECT_GLOBS = (".github/workflows/*.yml", "configs/*.json", "docs/*.md", "notebooks/*.ipynb", "scripts/*.py",
                 "src/llm_tuning/*.py", "src/llm_tuning/resources/*.json", "tests/*.py")
EVIDENCE_FILES = ("README.md", "baseline.json", "cli-validation.json", "reproduction.json", "test-results.txt",
                  "notebook-execution.json", "wheel-install.json", "wheel-smoke.json", "checkpoints/provenance.json",
                  "checkpoints/base.pt", "checkpoints/full.pt", "checkpoints/lora.pt")
REPORT_FILES = {"events.json", "summary.json", "manifest.json", "report.html", "trials.csv", "lineage.json",
                "final-test.json", "selection.json", "comparison.json", "protocol.json", "trajectories.png"}


def members():
    paths = {ROOT / name for name in ROOT_FILES}
    for pattern in PROJECT_GLOBS:
        paths.update(ROOT.glob(pattern))
    examples = ROOT / "examples"
    paths.update(examples / name for name in EVIDENCE_FILES)
    for case in ("qa", "qa-quick", "qa-search"):
        folder = examples / case
        paths.update(folder / name for name in verify(folder))
    paths.update(examples / "qa" / name for name in (
        "pilot.json", "batch-check-cpu.json", "batch-check-mps.json", "verification.json",
    ))
    for folder in sorted(examples.glob("[0-9][0-9]-*")) + [examples / "hf"]:
        for path in folder.glob("*"):
            if path.is_file() and path.suffix in {".png", ".json"} and not path.name.startswith("."):
                paths.add(path)
            elif path.is_dir() and not path.name.startswith("."):
                paths.update(p for p in path.iterdir() if p.name in REPORT_FILES)
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError("Release inputs must be existing regular files")
    return sorted(p.relative_to(ROOT).as_posix() for p in paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/LLM_Tuning_v0.4.zip")
    output = parser.parse_args().output
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in members()}
    manifest = "".join(f"{value}  {name}\n" for name, value in hashes.items())
    (ROOT / "CHECKSUMS.sha256").write_text(manifest, encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    names = sorted([*hashes, "CHECKSUMS.sha256"])
    with zipfile.ZipFile(output, "w") as archive:
        for name in names:
            member = zipfile.ZipInfo("llm-tuning/" + name)
            member.external_attr = 0o100644 << 16
            member.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(member, (ROOT / name).read_bytes())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == ["llm-tuning/" + name for name in names]
        assert archive.read("llm-tuning/CHECKSUMS.sha256").decode() == manifest
        for name, value in hashes.items():
            assert hashlib.sha256(archive.read("llm-tuning/" + name)).hexdigest() == value
    print(f"Verified {len(names)} files in {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
