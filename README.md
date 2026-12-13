# LLM tuning laboratory

Train a small causal decoder, tune it against held-out validation data, and inspect the arithmetic behind each decision. The default lab runs on one CPU thread using two bundled synthetic corpora. The optional Hugging Face lab starts with a locally pretrained GPT-2 and uses the same search policies.

Version 0.3 fixes cross-stage evaluation leakage, connects conditional TPE to real training, and adds paired comparisons with a locked final evaluation. The original seven notebooks, six educational weight optimizers, GP/EI, population-based training and inference examples are included. [Improvement report](IMPROVEMENT_REPORT.md)

## Install and run a first study

Use Python 3.11 or later. Run commands from the unpacked project root. Model and dataset paths in JSON resolve from the working directory.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell uses .venv\Scripts\Activate.ps1
python -m pip install -e ".[learn,dev,optuna]"
llm-tuning doctor
llm-tuning study --config configs/cpu-tpe-scratch-adamw.json --output runs/tpe
```

This study trains eight tiny transformers for 60 updates each. Four prior draws initialize the teaching TPE sampler. Subsequent trials fit densities to validation observations. The inner weight optimizer is the project's dense-tensor AdamW. Open `runs/tpe/report.html` to inspect the winner, or read `events.json` for the full history. Rerunning the command resumes the study. Give a changed configuration a new output directory.

A core-only installation uses `python -m pip install -e .`. The notebook and Optuna extras are optional. The exact validation environment is recorded for macOS arm64. [Environment snapshot](requirements-tested.txt)

## Compare methods at a stated budget

```bash
llm-tuning compare --config configs/paired-cpu.json --output runs/paired
llm-tuning compare --config configs/paired-cpu.json --output runs/paired --finalize
```

The first command runs seven policies or ablations on three search seeds crossed with two training seeds. `comparison.json` contains every proposal, full-budget incumbent, training cost and elapsed runtime. `selection.json` fixes the policy with the lowest mean validation NLL among equal-work candidates and takes its configuration from a preassigned seed pair. The second command confirms that one configuration on the fixed test split with three fresh training seeds.

Grid, random, GP and teaching TPE each start nine trials. Halving can spend fewer updates on those same starts or spend the matched 108 updates on twelve starts. Notebook 02 plots these trajectories and the variability across seed pairs. Its separate native-budget tour also exercises Hyperband, PBT and optional Optuna. [Measured comparison](examples/02-search/paired/comparison.json) · [Trajectory plot](examples/02-search/paired/trajectories.png)

## Adapt a common base

```bash
llm-tuning pretrain --steps 200 --output runs/base
llm-tuning study --config configs/finetune-conditional-tpe.json --output runs/conditional
```

Conditional TPE samples a training mode first. Full adaptation uses a log learning rate. LoRA uses a log learning rate and an integer rank. The full branch has no rank field in either the density model or the trial history. Each trial starts from the same base checkpoint. To tune one mode alone, use `configs/finetune-full.json` or `configs/finetune-lora.json`.

The device reports and instruction prompts share a partition of 576 name/device/status triples. Each test triple is absent from pretraining and instruction training. The four status-to-action rules are familiar. Notebook 03 reports both response-only NLL and the number of complete actions generated correctly. A matched scratch control measures what the pretrained base contributes at the selected full-model settings. For a standalone study whose selection is fixed, use `llm-tuning finalize --study runs/conditional --seeds 101 202 303`. PBT finalization scores the actual winning population checkpoint. [Dataset and provenance](docs/data.md) · [Transfer control](examples/03-finetuning/transfer-control.json)

## Search interfaces

| Method | Tiny decoder | Hugging Face full / PEFT LoRA |
| --- | --- | --- |
| Grid, random, GP expected improvement | Yes | Yes |
| Teaching TPE | Flat space or one full/LoRA branch selector | Flat learning rate and active rank |
| Optuna TPE | Optional library | Same optional library |
| Successive halving, Hyperband | Continue trial checkpoints | Continue committed rungs with optimizer and RNG state |
| Population-based training | Synchronous population and inherited weights | Tiny backend only |

Use the matching `configs/cpu-*.json` file with `llm-tuning study`. Grid evaluates its Cartesian product. Hyperband chooses its bracket sizes. `training.optimizer` selects PyTorch `adamw` or the educational `scratch-adamw` for tiny-model trials. The HF backend uses PyTorch AdamW. The report compares only candidates that reached the same final training horizon. [Methodology](docs/methodology.md) · [Source map and run files](docs/architecture.md)

### Offline Hugging Face exercise

```bash
python -m pip install -e ".[hf]"
python scripts/make_hf_demo.py --output runs/hf-base
llm-tuning hf-study --config configs/hf-demo-tpe.json --output runs/hf-tpe
llm-tuning hf-study --config configs/hf-demo-tpe.json --output runs/hf-tpe --finalize
```

The first script creates a byte tokenizer and a 23,104-parameter GPT-2 and pretrains it for 32 language updates. The TPE config runs six eight-update LoRA trials, then the explicit final command reloads the selected adapter. CPU, installed Python dependencies and a few MiB of working storage suffice for this model. No hosted service, account, third-party weights or GPU is needed. Supply your own compatible model directory with `configs/hf-local.example.json` for a pretrained-model experiment. [HF configuration and resources](docs/pretrained_models.md)

## Notebook route

| Lesson | Reconstruct and check |
| --- | --- |
| [05 · Weight optimization](notebooks/05_optimizers_from_scratch.ipynb) | Gradients through AdamW, moment and epsilon arithmetic, L2 versus decoupled decay, batch budget, numerical parity with PyTorch |
| [01 · Bayesian optimization](notebooks/01_bayesian_optimization.ipynb) | Gaussian conditioning, Cholesky solves, expected improvement and kernel sensitivity |
| [06 · TPE](notebooks/06_tpe_from_scratch.ipynb) | Quantile groups, truncated mixtures, discrete and conditional parameters, successive proposals, noisy rank reversal and Optuna comparison |
| [07 · Resource allocation](notebooks/07_resource_allocation.ipynb) | Successive halving, Hyperband brackets, a late-bloomer failure and PBT state inheritance |
| [02 · Train and compare](notebooks/02_training_and_search.ipynb) | Token-level training, native budgets, paired trials, trajectories and final confirmation |
| [03 · Fine-tuning](notebooks/03_finetuning_and_lora.ipynb) | Masked responses, LoRA gradients, transfer control, full-split greedy accuracy |
| [04 · Decoding and cost](notebooks/04_decoding_and_performance.ipynb) | Entropy, top-k/nucleus filtering, sampled responses and measured eager throughput |

Each notebook starts its own experiments. The embedded algorithm definitions are checked against the package by syntax tree. `scripts/build_deep_notebooks.py` regenerates lessons 05–07 after source edits. [Learning guide](docs/learning_guide.md)

## Use the measured checkpoints

```bash
llm-tuning generate --checkpoint examples/checkpoints/base.pt --prompt "The amber sensor is " --temperature 0
llm-tuning decode-study --checkpoint examples/checkpoints/full.pt --output runs/decoding.json
llm-tuning benchmark --checkpoint examples/checkpoints/full.pt --output runs/throughput.json
```

The decoding sweep uses development prompts. Timing uses eager full-context recomputation. Temperature, top-k and nucleus sampling affect generated text while teacher-forced NLL uses the original logits. [Checkpoint provenance and evidence](examples/README.md)

## Verify and reproduce

```bash
python -m pytest -q
python -m ruff check src tests scripts
python scripts/execute_notebooks.py --engine inprocess
python -m build
python scripts/package_project.py
```

The notebook runner clears execution state and starts a new Python process or Jupyter kernel per notebook. It writes trial artifacts beneath a fresh `notebook_output/` directory. Use one writer per study directory. Older checkpoints remain readable for inference. For protocol v2 adaptation, retrain the base so its split provenance can be verified. [Validation record](VALIDATION.md)

The measurements cover a tiny synthetic task on CPU. GPU training, external checkpoint quality and large-model scaling require separate experiments. MIT license.
