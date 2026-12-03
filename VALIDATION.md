# Validation record — llm-tuning 0.2.0

Validated 4 December 2026 on Linux x86_64, Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1. Exact installed versions are in `requirements-tested.txt`. These are completed checks, not a proposed test plan.

## Automated tests

`python -m pytest -q`: **88 passed**, no skipped tests, in **5.88 seconds**. One expected PEFT warning adjusts `fan_in_fan_out` for GPT-2 Conv1D projections; full and LoRA training/save/reload tests passed. The complete output is in `examples/test-results.txt`.

The new coverage includes:

- All six NumPy optimizer update rules against PyTorch in float64; explicit Adam bias correction and coupled-L2 versus decoupled-decay behavior.
- ScratchAdamW parameter groups, absent versus zero gradients, closure handling, training parity, and bit-exact CPU checkpoint resume.
- Analytic softmax/cross-entropy gradients against central finite differences and autograd.
- Truncated Parzen density normalization and sampling agreement, empty/duplicate/boundary observations, category smoothing, and log-transform Jacobian cancellation.
- TPE candidate selection, stable rank splitting, active-only conditional branches, validation of unsupported domains, and real TPE + ScratchAdamW study replay.
- Syntax-tree agreement between embedded notebook definitions and the corresponding package implementation.

Existing coverage continues to verify token accounting, response masking, data leakage checks, causal attention, LoRA gradients/frozen weights, GP/EI mathematics, resource budgets, optimizer/RNG/minibatch resume, PBT interruption recovery, decoding filters, and CLI behavior. Optional Hugging Face/PEFT integration tests use a local tiny GPT-2 fixture and perform actual training, save/reload, and held-out scoring.

`python -m ruff check src tests scripts`: **passed**.

## Notebook execution

All seven notebooks ran end to end in fresh Python processes using the installed package and a fresh output directory. This host prohibits Jupyter kernel sockets, so the supplied `--engine inprocess` runner used a real in-memory IPython kernel for each notebook, with rich display and plot capture. Ordinary network-connected kernel execution was not tested here; the delivered files are standard Jupyter notebooks.

| Notebook | Code cells | Embedded PNG outputs |
| --- | ---: | ---: |
| `01_bayesian_optimization.ipynb` | 9 | 6 |
| `02_training_and_search.ipynb` | 7 | 2 |
| `03_finetuning_and_lora.ipynb` | 8 | 1 |
| `04_decoding_and_performance.ipynb` | 7 | 1 |
| `05_optimizers_from_scratch.ipynb` | 17 | 4 |
| `06_tpe_from_scratch.ipynb` | 18 | 6 |
| `07_resource_allocation.ipynb` | 11 | 2 |
| **Total** | **77** | **22** |

The recorded per-notebook execution times total **88.5 seconds**. Every code cell has an execution count and no error output remains. `examples/notebook-execution.json` records individual timings. Default notebooks perform actual training; no prerecorded result is substituted for it.

## Observed experiments

Notebook 02 uses a 30-update final budget, fixed seeds, and different total resource budgets by method. These observations are illustrative, not an equal-compute ranking.

| Method | Best full-budget validation NLL | Total optimizer updates |
| --- | ---: | ---: |
| grid | 2.1593 | 270 |
| random | 2.3693 | 180 |
| bayes | 2.1098 | 180 |
| tpe | 2.1655 | 180 |
| successive-halving | 2.3693 | 100 |
| hyperband | 2.3693 | 110 |
| pbt | 2.2806 | 120 |
| optuna | 2.1850 | 180 |

Notebook 03 selects full adaptation with validation NLL **0.0496** and **84,576** trainable parameters, and LoRA adaptation with NLL **0.9914** and **4,608** trainable parameters. Both start from the same base model. These synthetic-task measurements do not establish which adaptation method is generally preferable.

Notebook 05 records **0.0** maximum absolute float64 error in its multi-step ScratchAdamW/PyTorch update comparison. After 20 actual transformer updates, validation NLL is **4.4204602852** with ScratchAdamW and **4.4204602457** with PyTorch AdamW; small float32 arithmetic differences are expected.

Notebook 06 compares random search, teaching TPE, and optional Optuna across **eight seeds and 24 objective calls per seed** on a synthetic objective. Its separate real-model study completes **six TPE + ScratchAdamW trials**, **120 updates**, with selected validation NLL **2.9551**. Notebook 07 demonstrates a slow starter being pruned, checks Hyperband continuation accounting, and completes a real **four-worker PBT run with 48 updates**. Full measured results, plots, and lineage are in `examples/`.

## Packaging and clean installation

- An isolated build produced a source distribution and wheel.
- A separate clean virtual environment installed the wheel with only declared core dependencies. Dependency wheels were reused from the local download cache; this check did not require optional notebook/Optuna/HF packages.
- `pip check` passed. Imports came from that environment's `site-packages` while running outside the source checkout.
- Packaged resources loaded all **432** training documents. New optimizer and TPE classes imported successfully.
- The documented `cpu-tpe-scratch-adamw.json` completed through the installed CLI: **eight trials**, **480 optimizer updates**, selected validation NLL **1.4165**. See `examples/wheel-install.json` and `examples/wheel-smoke.json`.
- The ZIP is checked for member CRCs, SHA-256 manifests, required source/data/notebook/documentation files, notebook execution outputs, and excluded caches/environments.

## Scope and limits

CPU behavior is verified. CUDA execution, large pretrained-model quality/memory use, real-world datasets, distributed serving, and cross-platform numerical equivalence were not tested. The optional HF tests validate integration using a random local fixture, not pretrained-model quality. Bundled checkpoints are original small synthetic-data models.

The TPE implementation is an independent-marginal teaching sampler with a one-level conditional-tree Python API; it does not reproduce all Optuna behavior. ScratchAdamW uses dense real tensors and basic parameter groups, without fused kernels, AMSGrad, or AMP integration. Small synthetic experiments do not establish algorithm superiority for LLMs.

Notebook 02 separates validation-driven selection from final test confirmation. Sampling studies use validation examples. PBT cost totals exclude recomputation of uncommitted partial rounds after interruptions; use uninterrupted runs for timing comparisons. Historical report paths identify the original measurement structure; snapshot folders omit intermediate checkpoints and are not resumable studies.
