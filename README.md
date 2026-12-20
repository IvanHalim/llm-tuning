# LLM tuning laboratory

How much does a supervised update change the answer a language model actually generates? Version 0.4 follows one externally pretrained model, **SmolLM2-135M-Instruct**, from its native chat template through full tuning and LoRA to a fixed SQuAD 1.1 assessment. The original one-thread synthetic experiments, six educational optimizers, search studies and local GPT-2 exercise remain available offline.

[Measured findings](docs/qa_findings.md) · [Frozen protocol](docs/qa_protocol.md) · [Model](docs/qa_model.md) · [Data and attribution](docs/qa_data.md) · [Scoring](docs/qa_scoring.md) · [v0.3 report](IMPROVEMENT_REPORT.md)

On the 64 held-out questions, unchanged F1 was **17.39**. Full tuning and LoRA reached **51.88** and **49.68** at seed 23. At seed 101 they reached **62.01** and **63.77**. Both fits improved short answers. Their ordering changed with the seed, while LoRA used less training memory in both runs.

## Inspect the real-model evidence offline

Use Python 3.11 or later from the project root. Create a virtual environment and install the core package. With dependencies installed, the last command recomputes answer scores from saved continuations and aggregates the saved per-example token losses. It needs neither a model download nor the HF extra.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell uses .venv\Scripts\Activate.ps1
python -m pip install -e .
llm-tuning qa-rescore --study examples/qa
```

Read the [locked settings](examples/qa/selection.json), [all final answers](examples/qa/final) and [paired results](examples/qa/summary.json). The final questions are a project-held-out subset of public SQuAD development data. Downstream separation cannot rule out earlier exposure. The [compact evidence](examples/README.md) includes a separate quick smoke test and a validation-only LoRA search.

## Run the pretrained comparison

Only `qa-acquire` contacts the model and dataset hosts. It downloads roughly 306 MB, verifies SHA-256 and saves a source manifest under `runs/qa-source`. Existing downloads stay untouched. Training and evaluation each verify those local files. For reproducibility, see [tested versions](requirements-tested.txt) and the [validation log](VALIDATION.md).

```bash
python -m pip install -e ".[hf]"
llm-tuning doctor
llm-tuning qa-acquire
export HF_HUB_OFFLINE=1
llm-tuning qa-prepare --config configs/qa-primary.json --output runs/qa-primary
llm-tuning qa-pilot --study runs/qa-primary
llm-tuning qa-train --study runs/qa-primary
llm-tuning qa-evaluate --study runs/qa-primary
llm-tuning qa-rescore --study runs/qa-primary
```

The optional pilot uses three training updates per mode, with no validation. If it changes your planned budget, prepare a new study directory before comparison. Training selects on validation, locks one winner per mode and runs any predeclared confirmation seeds. Evaluation verifies their validation predictions on reload and then generates final answers. Repeating a command reuses completed work. Paths are relative to the working directory. Pass the same `--source` directory when moving the verified inputs. Change profiles by pairing a different config with a fresh output directory.

| Configuration | Train / validation / final | Updates per trial | Use |
| --- | ---: | ---: | --- |
| [Quick](configs/qa-quick.json) | 8 / 4 / 6 | 2 | Complete workflow smoke test |
| [Primary](configs/qa-primary.json) | 128 / 40 / 64 | 32 | Two learning rates per mode, one more seed per selected setting |
| [Full](configs/qa-full.json) | 768 / 160 / 256 | 192 | Larger opt-in run with two repeat seeds |
| [Search](configs/qa-search.json) | 32 / 24 / unused | 8 | Random and teaching TPE with shared startup |

The QA profiles set their own thread counts and default to CPU FP32. Use `"device": "mps", "eval_device": "cpu"` for Metal training with CPU decoding on supported Apple systems. Native cached MPS decoding failed on the validation Mac. CUDA support is unmeasured. Allow about 6 GB of working disk for the primary study beyond dependencies. [Storage and recovery](docs/qa_model.md)

```bash
llm-tuning qa-prepare --config configs/qa-search.json --output runs/qa-search
llm-tuning qa-search --study runs/qa-search
```

The separate search fits the teaching TPE densities to **negative validation F1**. The legacy studies below still minimize token NLL. The larger profile overlaps already exposed public questions. Use a new held-out protocol for subsequent redesign.

## Run a first tiny study

```bash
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
| [08 · Supervised update](notebooks/08_supervised_update.ipynb) | Chat serialization, full passage masking, token-weighted LoRA gradients and measured SmolLM2 learning curves |
| [09 · Quality and cost](notebooks/09_qa_quality_and_cost.ipynb) | Score continuations, check selection, compare both seeds and reconstruct adaptive TPE decisions |

Lessons 01–07 start their own experiments. Install `.[learn,hf,optuna]` to execute all nine offline. Lesson 08 trains a temporary tiny fixture and replays measured curves. Lesson 09 uses saved predictions. The embedded algorithm definitions are checked against the package by syntax tree. `scripts/build_deep_notebooks.py` regenerates lessons 05–07 after source edits. [Learning guide](docs/learning_guide.md)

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

Code is [MIT licensed](LICENSE). SQuAD derivatives, including saved short answers and identifiers, are [CC BY-SA 4.0](docs/qa_data.md). The downloaded checkpoint is [Apache 2.0](docs/qa_model.md) and stays local.
