# Measured evidence

The original synthetic experiments are retained alongside the external pretrained study. SQuAD 1.1 derivatives in the QA evidence are attributed to Rajpurkar, Zhang, Lopyrev and Liang and Wikipedia contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We filtered and grouped IDs, retained reference answers and added model continuations, scores and timings. [Source, changes and terms](../docs/qa_data.md) Reproduce them from the project root with the commands in the validation record. [Validation record](../VALIDATION.md)

| Path | Contents |
| --- | --- |
| `qa/` | Measured SmolLM2 pilot, CPU/MPS batch checks, frozen IDs and sources, six training histories, raw validation and final generations, selected checkpoint hashes, replay checks and aggregate results |
| `qa-quick/` | Two-update real-checkpoint workflow smoke, with overlapping public questions |
| `qa-search/` | Short LoRA trials with shared startup, subsequent random and TPE proposals and complete validation predictions |
| `baseline.json` | Original revision, cross-stage overlap, reproduction of the old experiments and baseline test failure |
| `01-bayes/` | Synthetic GP observations, acquisition and kernel plots |
| `02-search/` | Eight native-budget policies with full event, CSV and HTML histories |
| `02-search/paired/` | Fixed protocol, 42 seed-by-policy runs, candidate parameters, cumulative costs, incumbent trajectories, locked selection and one final confirmation |
| `03-finetuning/` | Common-base full/LoRA studies, scratch transfer control, all-prompt greedy scores and final confirmation |
| `04-inference/` | Validation decoding sweep and eager throughput timings |
| `05-optimizers/` | Float64 parity and matched 20-update transformer runs |
| `06-tpe/` | Sequential density plots, eight-seed synthetic comparison, real flat and conditional TPE histories |
| `07-allocation/` | Hyperband cost trace and PBT schedules with donor lineage |
| `hf/` | Local GPT-2 base pretraining and PEFT LoRA TPE adapter trials and final held-out token NLL |
| `checkpoints/` | The original synthetic-data base and two validation-selected adaptations from notebook 03, with SHA-256 provenance |
| `cli-validation.json`, `reproduction.json` | Actual CLI configurations, counts, and cross-run checks |
| `notebook-execution.json`, `test-results.txt`, `wheel-*.json` | Notebook, test suite and installed-wheel verification |

The three small checkpoints are self-contained for tiny-model inference. For example, run `llm-tuning decode-study --checkpoint examples/checkpoints/full.pt --output runs/decoding.json`. The saved study summaries use relative checkpoint locators for the original complete run. Recreate the run to obtain intermediate checkpoints and optimizer states. The fine-tuning snapshot manifests locate the shipped base under `examples/checkpoints/`.

To collect the same compact subset after executing the seven notebooks and the documented conditional/HF examples, run `python scripts/export_evidence.py --notebook-output notebook_output/release`. Timings describe this machine. A new training run can have a different checkpoint byte hash because the checkpoint also records measured training time.
