"""Execute every notebook in a fresh kernel using this Python environment."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def clean_notebook(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    return nb


def inprocess_worker(notebook):
    """A fresh OS process per notebook; in-memory kernel avoids socket restrictions."""
    from ipykernel.inprocess.manager import InProcessKernelManager
    from IPython.utils.capture import capture_output
    manager = InProcessKernelManager()
    manager.start_kernel()
    shell = manager.kernel.shell
    shell.run_line_magic("matplotlib", "inline")
    nb = clean_notebook(notebook)
    count = 0
    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            count += 1
            cell.execution_count = count
            cell.outputs = []
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=True)
            if captured.stdout:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
            if captured.stderr:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
            for output in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
            if not result.success:
                raise RuntimeError(f"{notebook.name}: cell {count} failed\n{captured.stdout}\n{captured.stderr}") from (result.error_before_exec or result.error_in_exec)
        nbformat.validate(nb)
        nbformat.write(nb, notebook)
    finally:
        manager.shutdown_kernel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=600, help="Per-cell timeout in seconds")
    parser.add_argument("--output-root", type=Path, help="Fresh experiment directory; defaults to a new run")
    parser.add_argument("--engine", choices=["jupyter", "inprocess"], default="jupyter",
                        help="Use inprocess on hosts that prohibit kernel socket connections")
    parser.add_argument("--only", nargs="+", help="Two-digit lesson numbers, e.g. --only 08 09")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._worker:
        inprocess_worker(args._worker)
        return
    root = Path(__file__).resolve().parents[1]
    notebooks = sorted((root / "notebooks").glob("*.ipynb"))
    if args.only:
        notebooks = [p for p in notebooks if p.name[:2] in args.only]
        if {p.name[:2] for p in notebooks} != set(args.only):
            parser.error("Unknown notebook number")
    run_parent = root / "notebook_output"
    run_parent.mkdir(exist_ok=True)
    output = args.output_root.resolve() if args.output_root else Path(tempfile.mkdtemp(prefix="validation-", dir=run_parent))
    output.mkdir(parents=True, exist_ok=True)
    os.environ["LLM_TUNING_NOTEBOOK_OUTPUT"] = str(output)
    os.environ["MPLBACKEND"] = "Agg"
    results = []
    with tempfile.TemporaryDirectory(prefix="llm-kernel-") as directory:
        path = Path(directory) / "kernels" / "llm-tuning-validation"
        path.mkdir(parents=True)
        (path / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                                     "display_name": "LLM Tuning validation", "language": "python"}))
        previous = os.environ.get("JUPYTER_PATH", "")
        os.environ["JUPYTER_PATH"] = directory + (os.pathsep + previous if previous else "")
        try:
            for notebook in notebooks:
                start = time.perf_counter()
                nb = clean_notebook(notebook)
                if args.engine == "inprocess":
                    count = sum(c.cell_type == "code" for c in nb.cells)
                    subprocess.run([sys.executable, "-Xfrozen_modules=off", __file__, "--_worker", str(notebook)],
                                   cwd=root, check=True, timeout=args.timeout * max(1, count))
                    nb = nbformat.read(notebook, as_version=4)
                else:
                    manager = KernelManager(kernel_name="llm-tuning-validation")
                    client = NotebookClient(nb, km=manager, timeout=args.timeout, kernel_name="llm-tuning-validation",
                                            resources={"metadata": {"path": str(root)}})
                    try:
                        client.execute()
                    finally:
                        if manager.has_kernel:
                            manager.shutdown_kernel(now=True)
                    nbformat.write(nb, notebook)
                row = {"notebook": notebook.name, "seconds": time.perf_counter() - start,
                       "code_cells": sum(c.cell_type == "code" for c in nb.cells), "status": "passed", "engine": args.engine}
                results.append(row)
                print(json.dumps(row), flush=True)
        finally:
            os.environ["JUPYTER_PATH"] = previous
    report = {"python": sys.version.split()[0], "output_root": str(output), "notebooks": results}
    (output / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    print("EXECUTION_REPORT=" + str(output / "execution.json"), flush=True)


if __name__ == "__main__":
    main()
