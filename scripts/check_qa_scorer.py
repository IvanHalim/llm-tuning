"""Compare against a local copy of the reviewed SQuAD v1.1 evaluator (docs/qa_scoring.md)."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from llm_tuning.qa_metrics import score

REVIEWED_SHA256 = "f5a673dbbd173e29e9ea38f1b2091d883583b77b3a4c17144b223fb0f2f9bd09"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluator", type=Path)
    parser.add_argument("artifacts", type=Path, nargs="*", help="Optional QA generation JSON files")
    args = parser.parse_args()
    script = args.evaluator.read_bytes()
    if sha256(script).hexdigest() != REVIEWED_SHA256:
        parser.error("This file does not match the reviewed upstream script")

    texts = ["", "The", "blue", "Blue blue!", "red blue", "blue red", "A red\ncar",
             "car", "red-blue", "blue—red", "Straße", "STRASSE", "An answer is blue."]
    batches = {"cross_product": [(text, [ref]) for text, ref in product(texts, repeat=2)],
               "multiple_references": [(text, ["blue", "the red car"]) for text in texts]}
    for file in args.artifacts:
        rows = json.loads(file.read_text(encoding="utf-8"))["records"]
        batches[str(file)] = [(r["prediction"], r["answers"]) for r in rows]

    with TemporaryDirectory() as folder:
        data = Path(folder) / "examples.json"
        output = Path(folder) / "predictions.json"
        for label, pairs in batches.items():
            questions = [{"id": str(i), "answers": [{"text": ref} for ref in refs]}
                         for i, (_, refs) in enumerate(pairs)]
            data.write_text(json.dumps({"version": "1.1",
                                        "data": [{"paragraphs": [{"qas": questions}]}]}))
            output.write_text(json.dumps({str(i): text for i, (text, _) in enumerate(pairs)}))
            # Pass the exact digest-checked bytes. Isolate from user site and PYTHONPATH.
            result = subprocess.run([sys.executable, "-I", "-S", "-", data, output],
                                    input=script, cwd=folder, capture_output=True, check=True)
            upstream = json.loads(result.stdout)
            ours = [score(text, refs) for text, refs in pairs]
            errors = {metric: abs(sum(r[metric] for r in ours) / len(ours) - upstream[key])
                      for metric, key in [("em", "exact_match"), ("f1", "f1")]}
            print(label, len(pairs), "absolute errors", errors)
            if max(errors.values()) > 1e-10:
                raise AssertionError("SQuAD 1.1 scorer disagreement")


if __name__ == "__main__":
    main()
