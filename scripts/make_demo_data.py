"""Rebuild both offline corpora from one partition of the underlying device triples."""
import argparse
import json
from pathlib import Path

from llm_tuning.fixtures import dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "src/llm_tuning/resources")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for task in ("language", "instructions"):
        data = dataset(task)
        (args.output / f"{task}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(task, {k: len(v) for k, v in data["splits"].items()})


if __name__ == "__main__":
    main()
