"""Check and copy only compact, attributable QA evidence into the release tree."""
import argparse
from pathlib import Path
import shutil

from llm_tuning.qa_metrics import summarize
from llm_tuning.qa_protocol import manifest_at, read
from llm_tuning.qa_study import rescore
from llm_tuning.utils import file_sha256, fingerprint


def evidence_files(study):
    """Derive filenames from the frozen plan, never glob the training directory."""
    manifest = manifest_at(study)
    cfg = manifest["config"]
    files = ["manifest.json"]
    if "search" in cfg:
        files.append("search.json")
        spec = cfg["search"]
        trials = [f"shared-{i}" for i in range(spec["startup"])]
        trials += [f"{kind}-{i}" for kind in ("random", "adaptive")
                   for i in range(spec["startup"], spec["trials"])]
    else:
        files.extend(["summary.json", "verified.json", "selection.json"])
        selection = read(study / "selection.json")
        trials = ["base"] + [f"{m}-{i}" for m in ("full", "lora")
                             for i in range(len(cfg[f"{m}_rates"]))]
        trials += [f"{m}-{s}" for s in cfg["confirmation_seeds"] for m in ("full", "lora")]
        for arm, trial in selection["arms"].items():
            if trial["trial_id"] not in trials or arm not in ["full", "lora", *trials]:
                raise ValueError("Invalid selected ID")
            files.append(f"final/{arm}.json")
            if arm != "base":
                files.append(f"replay/{trial['trial_id']}.json")
    for name in trials:
        files.append(f"validation/{name}.json")
        if name != "base":
            files.append(f"training/{name}.json")
    return sorted(files)


def verify(study):
    m = manifest_at(study)
    names = evidence_files(study)
    for name in names:
        path = study / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked file {name}")
        record = read(path)
        if path.parent.name not in ("validation", "final"):
            continue
        split = path.parent.name
        rows = record["records"]
        if record["signature"] != m["signature"] or any(
            {"context", "question", "prefix", "target", "prompt"} & r.keys() for r in rows
        ):
            raise ValueError(f"Wrong study or raw training material in {name}")
        if summarize(rows, expected_ids=m["ids"][split]) != record["metrics"]:
            raise ValueError(f"Scoring mismatch in {name}")
        trial = record["trial_id"]
        if trial == "base":
            identity = m["sources"]["files"]["model/model.safetensors"]["sha256"]
        else:
            stats = read(study / "training" / f"{trial}.json")
            if stats["updates"] != m["config"]["updates"] or stats["signature"] != m["signature"]:
                raise ValueError(f"Incomplete training for {trial}")
            identity = fingerprint(stats["files"])
        if record["checkpoint"] != identity or any(r["checkpoint"] != identity for r in rows):
            raise ValueError(f"Checkpoint mismatch in {name}")
    if "search" in m["config"]:
        for trace in read(study / "search.json").values():
            for row in trace:
                validation = read(study / "validation" / (row["trial_id"] + ".json"))
                if row["f1"] != validation["metrics"]["f1"]:
                    raise ValueError("Search score mismatch")
    else:
        frozen = read(study / "selection.json")
        replay = read(study / "verified.json")
        if replay["selection"] != file_sha256(study / "selection.json"):
            raise ValueError("Selection lock changed")
        for folder, entries in [("validation", frozen["validation_files"]), ("replay", replay["replay"])]:
            for key, digest in entries.items():
                if file_sha256(study / folder / f"{key}.json") != digest:
                    raise ValueError("Changed validation evidence")
        if rescore(study) != read(study / "summary.json"):
            raise ValueError("Reconstructed report differs")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in verify(args.study):
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.study / name, dest)
    print(f"Verified {len(verify(args.output))} files in {args.output}")


if __name__ == "__main__":
    main()
