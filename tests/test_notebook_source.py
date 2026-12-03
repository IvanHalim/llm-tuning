"""Prevent the educational implementations drifting from the tested package."""
import ast
import importlib
import inspect
import json
from pathlib import Path


def test_embedded_algorithm_definitions_match_tested_source():
    root = Path(__file__).resolve().parents[1]
    checked = []
    for path in (root / "notebooks").glob("*.ipynb"):
        notebook = json.loads(path.read_text())
        for cell in notebook["cells"]:
            symbol = cell.get("metadata", {}).get("source_symbol")
            if symbol:
                module, name = symbol.split(":")
                source = cell["source"]
                if isinstance(source, list):
                    source = "".join(source)
                actual = inspect.getsource(getattr(importlib.import_module(module), name))
                assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(actual)), (path.name, symbol)
                checked.append(symbol)
    assert "llm_tuning.optimizers:ScratchAdamW" in checked
    assert "llm_tuning.tpe:IndependentTPE" in checked
    assert "llm_tuning.tpe:ConditionalTPE" in checked
