"""Compare decisions, costs and outcomes from two independently run paired protocols."""
import argparse
import json
from pathlib import Path

from llm_tuning.utils import atomic_json


def read(path):
    return json.loads(path.read_text())


def check(first, second):
    a, b = (read(folder / "comparison.json") for folder in (first, second))
    for field in ("protocol", "selection", "arms"):
        if a[field] != b[field]:
            raise ValueError(f"Reproduction differs in {field}")
    if len(a["runs"]) != len(b["runs"]):
        raise ValueError("Different run counts")
    for left, right in zip(a["runs"], b["runs"]):
        measured = {"train_seconds", "elapsed_seconds", "resumed"}
        if ({k: v for k, v in left.items() if k not in measured}
                != {k: v for k, v in right.items() if k not in measured}):
            raise ValueError(f"Reproduction differs at {left['arm']}, "
                             f"search {left['search_seed']}, training {left['training_seed']}")
    confirmations = [folder / "final-test.json" for folder in (first, second)]
    if confirmations[0].exists() != confirmations[1].exists():
        raise ValueError("Only one run has been finalized")
    if confirmations[0].exists() and read(confirmations[0]) != read(confirmations[1]):
        raise ValueError("Different confirmation scores")
    return {"matching_runs": len(a["runs"]), "matching_configurations": sum(r["trials"] for r in a["runs"]),
            "matching_observations": sum(len(r["trajectory"]) for r in a["runs"]),
            "matching_optimizer_updates": sum(r["updates"] for r in a["runs"]),
            "matching_target_tokens": sum(r["target_tokens"] for r in a["runs"]),
            "matching_input_slots": sum(r["input_slots"] for r in a["runs"]),
            "matching_final_report": confirmations[0].exists(), "protocol_digest": a["selection"]["protocol_digest"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check(args.first, args.second)
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
