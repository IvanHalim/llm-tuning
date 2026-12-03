# llm-tuning

**Version 0.2 — algorithm internals edition.** Learn how the optimizers and samplers work, then use them in real small-model experiments.

A reproducible learning project for **language-model hyperparameter search, fine-tuning, and inference experiments**. It carries the Gaussian-process and acquisition-function ideas from `bayesopt` into real transformer training.

This is a new standalone Python project. It does not modify the older R portfolio-optimization project. The default model is a small byte-level decoder trained on bundled synthetic text, so every core experiment runs on a CPU without an API key or downloaded model. An optional integration tunes locally downloaded Hugging Face causal language models.

## What works

| Area | Implementation |
| --- | --- |
| Search foundations | Grid, random, Gaussian-process Bayesian optimization with expected improvement, successive halving, Hyperband, synchronous population-based training |
| TPE internals | Truncated Parzen mixtures, smoothed category masses, log transforms, candidate density ratios, and a one-level conditional tree |
| Optimizer internals | Explicit SGD, momentum, AdaGrad, RMSProp, Adam, and AdamW; numerical parity against PyTorch |
| Library comparison | Optional Optuna TPE, using the same training objective and budget |
| Language model | Pre-norm causal decoder, AdamW, warmup/cosine schedule, token-weighted gradient accumulation |
| Fine-tuning | Full-model updates and explicit LoRA attention adapters; response-only supervised loss |
| Experiments | JSON configuration, fixed train/validation/test documents, checkpoints, replay/resume, actual cost counters |
| Evaluation | Validation selection at the same final budget, explicit final test evaluation, independent seed confirmation |
| Inference | Temperature, top-k, nucleus sampling, exact-match/diversity diagnostics, measured batch/length throughput |
| Optional pretrained models | Local Hugging Face full/PEFT LoRA tuning with random or GP search; no automatic downloads |
| Learning material | Seven executed notebooks with derivations, complete algorithm definitions, numerical checks, failure cases, and measured experiments |

The foundational search algorithms, teaching TPE, optimizer updates, decoder, and tiny-model LoRA are implemented here. PyTorch supplies autodiff and kernels; NumPy/SciPy supply array operations and numerical primitives. Optuna and Hugging Face integrations are explicitly optional.

## Install

Use Python 3.11 or later (validated on Python 3.12). From the extracted `llm-tuning` directory:

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# CPU-only Linux/Windows; macOS users can use: python -m pip install torch
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[learn,dev,optuna]"
llm-tuning doctor
```

For GPU PyTorch, use the [official installer](https://pytorch.org/get-started/locally/) matching your platform, then install this project. Default CLI experiments use one CPU thread; set `llm-tuning --threads 4 ...` to change it. Training supports `cpu` and `cuda`; GPU validation was not performed for this release.

## First experiment

```bash
llm-tuning study --config configs/cpu-bayes.json --output runs/bayes
```

Open `runs/bayes/report.html` in a browser. It includes actual validation losses, training cost, and trial rows you can filter by budget. JSON and CSV are alongside it. Running the same command resumes incomplete work or returns the completed result. Use a **new output directory** after changing data or configuration.

The default runs eight real training trials of 60 optimizer updates each. This is a short teaching experiment, not a statistical benchmark. `examples/` contains measured results and executed notebooks show working outputs; see [VALIDATION.md](VALIDATION.md) for the actual verification record.

To compare policies, edit `method` in a copied config, or use the provided files:

```bash
llm-tuning study --config configs/cpu-random.json --output runs/random
llm-tuning study --config configs/cpu-halving.json --output runs/halving
llm-tuning study --config configs/cpu-hyperband.json --output runs/hyperband
llm-tuning study --config configs/cpu-pbt.json --output runs/pbt
llm-tuning study --config configs/cpu-optuna.json --output runs/optuna
```

For a full run using both new teaching implementations:

```bash
llm-tuning study --config configs/cpu-tpe-scratch-adamw.json --output runs/tpe-scratch
```

`method: "tpe"` selects this project's independent-marginal TPE. `method: "optuna"` continues to select Optuna's TPE. Set `training.optimizer: "scratch-adamw"` to use our tensor update equations; `"adamw"` remains the default PyTorch optimizer. These names deliberately distinguish algorithm implementations. The teaching one-level conditional tree is a Python/notebook API, not a conditional CLI search space.

`grid` evaluates the whole Cartesian grid. Hyperband determines its own number of trials; `trials` applies to random, GP, teaching TPE, SH, PBT population, and Optuna. **Trial count alone is not a fair compute budget.** Compare total updates, target tokens, input slots, and wall time. The notebook makes this distinction explicit.

After choosing your method and configuration using validation only:

```bash
llm-tuning finalize --study runs/bayes --seeds 101 202 303
```

This retrains the selected configuration with independent seeds, then evaluates the fixed test split. It reports mean NLL and sample SD, not an exaggerated confidence interval. PBT instead evaluates its selected final checkpoint because its learned schedule and inherited weights are part of the result.

## Fine-tuning

```bash
llm-tuning pretrain --steps 200 --output runs/base
llm-tuning study --config configs/finetune-full.json --output runs/full
llm-tuning study --config configs/finetune-lora.json --output runs/lora
```

Both configurations start from `runs/base/checkpoint.pt` and use the bundled instruction dataset. Full fine-tuning changes all parameters; LoRA freezes the base and trains low-rank updates to the attention projections. The LoRA study searches rank as well as learning rate. Rank and alpha remain distinct hyperparameters; `alpha/rank` is the adapter scale. All JSON paths resolve from the current working directory, so run these commands at the project root.

## Decoding and inference

Use the `checkpoint` path in your study's `summary.json`:

```bash
llm-tuning generate --checkpoint runs/base/checkpoint.pt --prompt "The device " --temperature 0.8
llm-tuning benchmark --checkpoint runs/base/checkpoint.pt --output runs/benchmark.json
# Replace this path with the selected fine-tuned checkpoint:
llm-tuning decode-study --checkpoint runs/lora/trials/bayes-0000/checkpoint.pt --output runs/decoding.json
```

The decoder uses eager full-context recomputation, with no KV cache. Throughput measurements include the generation loop and do not estimate serving throughput for a production LLM. Temperature/top-k/top-p change generation; they do **not** change the ordinary teacher-forced validation NLL.

Small measured checkpoints are included for immediate use:

```bash
llm-tuning generate --checkpoint examples/checkpoints/base.pt --prompt "The amber sensor is " --temperature 0
```

See `examples/README.md` for exact provenance, an instruction-generation example, and the measured reports.

## Notebook route

```bash
jupyter lab
```

| Notebook | What you learn |
| --- | --- |
| `01_bayesian_optimization.ipynb` | Gaussian conditioning algebra, Cholesky solves, EI derivation/integration check, kernel assumptions |
| `02_training_and_search.ipynb` | Actual training, eight search policies, resource accounting, held-out confirmation |
| `03_finetuning_and_lora.ipynb` | Response-only targets, low-rank updates, analytic gradients, zero-initialization behavior |
| `04_decoding_and_performance.ipynb` | Temperature/entropy, top-k/top-p filtering, generation metrics and measured throughput |
| **`05_optimizers_from_scratch.ipynb`** | **Backprop/gradient checks → SGD → momentum → AdaGrad → RMSProp → Adam → AdamW; hand calculations and PyTorch parity** |
| **`06_tpe_from_scratch.ipynb`** | **Quantile split → density estimation → EI/density-ratio derivation → candidate sampling → conditional branches → Optuna comparison** |
| **`07_resource_allocation.ipynb`** | **Successive halving, Hyperband brackets, late-bloomer failure case, PBT state inheritance and actual population traces** |

For the algorithm-learning route, start with **05 → 01 → 06 → 07**, then work through the training/fine-tuning/inference applications. Each notebook is independently executable. Read [docs/learning_guide.md](docs/learning_guide.md) for prerequisites, implementation boundaries, and suggested exercises.

The new notebooks contain complete implementation cells copied from the tested source. A test compares their syntax trees against the package so explanations and actual code cannot silently diverge. The optimizer lesson also derives small update functions directly and checks the updates numerically.

Notebooks do not install packages, download data, or depend on outputs from another notebook. They write to `notebook_output/`. Runtime depends on your CPU. Set `LLM_TUNING_NOTEBOOK_OUTPUT` to a new directory after changing code, or use the runner, which chooses a fresh run directory by default.

## Your data and larger models

See [docs/data.md](docs/data.md) for plain-text and prompt/response JSON schemas and leakage checks. Set `corpus_path` in a study config to use your own document splits. The default byte vocabulary has 259 symbols, so vocabulary fitting cannot leak test text.

See [docs/pretrained_models.md](docs/pretrained_models.md) for the optional local pretrained model workflow:

```bash
python -m pip install -e ".[hf]"
# First edit model_path in your own copy of configs/hf-local.example.json
llm-tuning hf-study --config my-hf-config.json --output runs/hf
```

## Verification and scope

```bash
python -m pytest
python -m ruff check src tests scripts
python scripts/execute_notebooks.py
python -m build
```

If your host prohibits Jupyter kernel socket connections, use `python scripts/execute_notebooks.py --engine inprocess`. This executes each notebook in a separate fresh Python process using an in-memory IPython kernel and captures plots and cell outputs.

This is a single-process research/learning tool. It does not implement Ray Tune, distributed scheduling, QLoRA, quantized training, KV caching, or production serving. Kernel hyperparameters in the teaching GP are fixed. Synthetic template results cannot establish performance on natural-language tasks or billion-parameter LLMs. See [docs/methodology.md](docs/methodology.md), [docs/architecture.md](docs/architecture.md), and [docs/references.md](docs/references.md).

Do not run two processes against the same output directory. Checkpoints include model, optimizer, sampler, and RNG state; changing dependency versions or hardware can change numerical results. Exact installed package versions are recorded in `requirements-tested.txt` as a validation snapshot, not a portable GPU lockfile.

MIT license. The bundled data is original synthetic material; no external model weights are redistributed.

## Upgrading from 0.1

This ZIP is the complete updated project. Keep the repository name `llm-tuning`. Existing source/data/configuration workflows remain available, and the old tiny-model checkpoints still load for inference. Use **new output directories** for 0.2 studies: resume guards intentionally reject runs created with different implementation code/configuration identities. No GitHub operation is needed to use the ZIP. See [CHANGELOG.md](CHANGELOG.md).
