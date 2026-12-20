# Code map

| Module | Responsibility |
| --- | --- |
| `fixtures.py` | Shared semantic partition, text rendering and cross-stage checks |
| `comparison.py` | Crossed training/search seeds, resource accounting, validation trajectories and selection lock |
| `data.py` | Strict split schema, normalized duplicate checks, fixed byte tokenizer, target masking/chunking |
| `model.py` | Pre-norm decoder, causal attention, explicit attention LoRA, parameter counts |
| `training.py` | AdamW loop, token-weighted gradient accumulation, fixed-horizon schedule, checkpoint restore, evaluation |
| `space.py` | Numeric/log/int/categorical priors, grid generation, normalized and one-hot features |
| `optimizers.py` | NumPy optimizer progression, observable moment state, dense tensor ScratchAdamW, gradient checks |
| `tpe.py` | Normalized Parzen densities, flat TPE and one-level conditional tree sampling |
| `bo.py` | RBF GP posterior and minimization expected improvement using Cholesky solves |
| `search.py` | Shared serial grid/random/GP/TPE/Optuna/SH/Hyperband policies over a validation objective |
| `study.py` | Experiment identities, persisted metrics, resume, synchronous PBT and explicit finalization |
| `inference.py` | Sampling, exact-match/diversity diagnostics, eager throughput, Pareto filtering |
| `hf.py` | Optional local pretrained-model full/PEFT LoRA search |
| `report.py` | Measured CSV and portable HTML reports |
| `qa_source.py`, `qa_data.py` | Opt-in acquisition, verified local sources, grouped sampling, duplicate audits and chat token boundaries |
| `qa_protocol.py`, `qa_study.py` | Immutable inputs, fresh subprocesses, validation decisions and explicit finalization |
| `qa_worker.py`, `qa_engine.py` | Offline trial operations, shifted labels, recovery, AdamW, PEFT and greedy inference |
| `qa_metrics.py`, `qa_search.py` | Whole-answer scoring, paired differences and validation-only TPE comparison |
| `legacy.py` | Version compatibility for the exact reviewed v0.3 tiny and local HF modules |
| `cli.py` | User commands and thread settings |

There is no web server, background service, credential handling, network request in the default runtime, or dependency on the old R repository. The default model's tensor operations are PyTorch; its architecture and LoRA implementation are readable source. Numerical primitives are NumPy/SciPy; GP/BO logic is not delegated to a black-box tuning library.

Each tiny-model study directory contains:

```text
manifest.json              configuration, identity, environment, dataset fingerprint
summary.json               full-budget winner and measured aggregate cost
trials.csv / report.html   reviewable trial metrics
trials/<id>/checkpoint.pt  model, optimizer, RNG, sampler, counters
trials/<id>/metrics-N.json one completed budget evaluation
trials/<id>/status.json    latest attempt, including a running marker after an abrupt exit
trials/<id>/failure.json   error type, parameters and budget for a failed/interrupted call
final-test.json            created only by explicit finalization
```

PBT additionally keeps transactional per-round population checkpoints and donor/recipient lineage. Report files contain relative trial checkpoint paths. Portable source/data/notebooks belong in version control; generated `runs/`, `.venv/`, and notebook experiment directories are ignored. `examples/` is an intentionally small measured snapshot, not required runtime state.

To add an objective unrelated to the tiny model, reuse `run_search` with `objective(trial_id, params, cumulative_budget) -> validation_loss`. To add an architecture parameter, expose a compatible `ModelConfig` field and a valid search space. Context/tokenizer changes are deliberately rejected inside one study because they alter the evaluation target/context and undermine direct NLL comparisons. PBT only mutates learning rate and weight decay; dynamic architecture changes would require explicit optimizer and tensor migration semantics.

## QA files and replay

A QA study writes the frozen input and implementation manifest first. The raw local rows in `data/` stay outside the release. Worker failures appear under `trials/<id>/<phase>/` or `attempts/<id>/<phase>/` for subprocess exits. The last committed intermediate checkpoint is `trials/<id>/recovery.pt`. Only a complete saved model or adapter leads to a training report. An interrupted evaluation can reuse that model. Validation rows include per-example loss sums and raw continuations. The selection file hashes the candidates' validation reports, and `verified.json` binds that decision to fresh-process replay checks. The `final/` and `summary.json` files are produced only by explicit finalization.

For a complete study use `python scripts/export_qa.py --study runs/qa-primary --output examples/qa`. This validates frozen IDs, checkpoint identities, file hashes and metrics while exporting an allowlist of JSON files. It excludes the raw data, model states and recovery directory. The independent `qa-rescore` command uses the compact reports and the installed scorer, without loading Transformers.
