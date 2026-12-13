"""Collect compact notebook/CLI results and the three selected tiny checkpoints."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from llm_tuning.utils import atomic_json, file_sha256


def copy_report(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("events.json", "summary.json", "manifest.json", "report.html", "trials.csv",
                 "lineage.json", "final-test.json"):
        if (source / name).exists():
            shutil.copyfile(source / name, dest / name)
        elif name in {"final-test.json", "lineage.json"}:
            # A new reproduction can select a different winner.
            (dest / name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook-output", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--destination", type=Path, default=Path("examples"))
    args = parser.parse_args()
    root, dest = args.notebook_output, args.destination
    report = json.loads((root / "execution.json").read_text())
    report["output_root"] = root.name
    for item in report["notebooks"]:
        lesson = next(root.glob(item["notebook"][:2] + "-*"))
        target = dest / lesson.name
        target.mkdir(parents=True, exist_ok=True)
        for path in lesson.iterdir():
            if path.is_file() and path.suffix in {".png", ".json"}:
                shutil.copyfile(path, target / path.name)
            elif (path / "summary.json").exists():
                copy_report(path, target / path.name)
    atomic_json(dest / "notebook-execution.json", report)
    paired = dest / "02-search/paired"
    paired.mkdir(parents=True, exist_ok=True)
    for name in ("comparison.json", "protocol.json", "selection.json", "final-test.json", "trajectories.png"):
        shutil.copyfile(root / "02-search/paired" / name, paired / name)
    fine = root / "03-finetuning"
    checkpoints = dest / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fine / "base.pt", checkpoints / "base.pt")
    provenance = {"base": {"task": "language", "steps": 120, "notebook": "03_finetuning_and_lora.ipynb",
                           "sha256": file_sha256(checkpoints / "base.pt")}}
    for mode in ("full", "lora"):
        summary = json.loads((fine / mode / "summary.json").read_text())
        selected = checkpoints / f"{mode}.pt"
        shutil.copyfile(fine / mode / summary["checkpoint"], selected)
        provenance[mode] = {"task": "instructions", "notebook": "03_finetuning_and_lora.ipynb",
                            "sha256": file_sha256(selected), "base_sha256": provenance["base"]["sha256"],
                            "selected_trial": summary["best"]["trial_id"], "params": summary["best"]["params"],
                            "validation_nll": summary["best"]["validation_nll"],
                            "trainable_parameters": summary["best"]["trainable"], "steps": summary["best"]["budget"]}
        manifest = dest / "03-finetuning" / mode / "manifest.json"
        data = json.loads(manifest.read_text())
        data["config"]["base_checkpoint"] = "examples/checkpoints/base.pt"
        atomic_json(manifest, data)
    for name, entry in provenance.items():
        snapshot = torch.load(checkpoints / f"{name}.pt", map_location="cpu", weights_only=True)
        entry.update(corpus_digest=snapshot["corpus_digest"], split_protocol=snapshot["split_protocol"],
                     training_seed=snapshot["train_config"]["seed"])
    atomic_json(checkpoints / "provenance.json", provenance)
    copy_report(args.runs / "conditional", dest / "06-tpe/conditional-training")
    copy_report(args.runs / "hf-base/pretrain", dest / "hf/pretrain")
    copy_report(args.runs / "hf-tpe", dest / "hf/tpe-lora")


if __name__ == "__main__":
    main()
