# Improvement report · 0.3.0

## Baseline

The starting revision was `dd5a084a0654e17222185ca8ea146cde4db6ff3d`. I ran its tests and all seven original notebooks from a separate archive of that revision. All 77 original notebook code cells ran. The original eight-trial TPE/ScratchAdamW CLI example reached validation NLL 1.41650 at 480 updates. The original full/LoRA lesson reproduced at 0.04960 and 0.99045 response NLL on this Mac. The archived values were 0.04959 and 0.99141. [Baseline evidence](examples/baseline.json)

- **Cross-stage overlap.** Joining reports and instructions by name, device, status **and correct action** found 57/72 instruction validation examples and 58/72 test examples in language pretraining. Their literal prompt strings differed. The previous measurements mixed transfer to a new format with generalization to unseen combinations.
- **Optimizer parity.** The baseline suite passed 87/88 on macOS arm64 with Torch 2.6.0. Three of 48 entries in one float32 parameter tensor exceeded the multi-step comparison tolerance. The largest absolute difference was 0.0000031054. The prior Linux validation record used a different Torch version.
- **Workflow gaps.** The Python conditional TPE sampler worked, but study JSON accepted only flat dimensions. HF accepted random and GP alone and restarted unfinished trials from the base. Saving a manifest sorted its JSON keys while proposals followed the original key order. Reconstructing a nonalphabetical space could assign random draws to different parameters.
- **Evidence gaps.** The original 30-update notebook compared one search seed and one ordinary training seed. Its eight methods spent between 100 and 270 updates. Notebook 06 already used eight seeds on a synthetic function. That experiment answered a different question from the real-training comparison.
- **Existing strengths.** Token-weighted masking/accumulation, held-out finalization, checkpointed RNG, analytic GP/EI, LoRA gradients and substantial optimizer/TPE derivations already existed. They remain part of the lab.

## What changed

**Evaluation.** Seed 1804 assigns all 576 semantic keys before either rendering. Every original instruction prompt, label and split is preserved. Language pretraining, instruction tuning and validation now respect the same assignment. Runtime checks validate declared fixture membership and base checkpoint ancestry. Tests independently parse both text formats, verify the actions, check zero cross-split overlaps, and pin the original instruction test-set digest. Changing only test labels leaves proposals, scores and selection unchanged. External base pretraining remains a separate provenance question. [Data contract](docs/data.md) · [Tests](tests/test_protocol.py)

**Teaching.** Notebook 05 unrolls the moment estimates, calculates the effect of epsilon above and below the square root, separates L2 from decay, and checks compound decay when the batch size changes at fixed example count. ScratchAdamW now evaluates the same recurrence in eager PyTorch's arithmetic order. The original parity tolerance passes. Notebook 06 plots both fitted densities and the next proposal at 4, 7 and 12 observations. A near-tie exercise changes a single validation loss and checks the resulting good-group assignment. The real TPE study and the Optuna comparator use separate, named implementations. [AdamW lesson](notebooks/05_optimizers_from_scratch.ipynb) · [TPE lesson](notebooks/06_tpe_from_scratch.ipynb)

**Training workflows.** Conditional study JSON routes to the tested TPE tree. Rank appears only in LoRA trials. JSON parameter order is canonical for replay. The HF adapter now supports seven serial policies, including teaching TPE, optional Optuna and actual continuation for halving and Hyperband. HF rungs commit after model/adapter and continuation state are saved. Both backends record failures and interruptions. A forced interruption during HF promotion reproduced uninterrupted loss and token counts for both full and LoRA. Tiny PBT retains its population-specific state and lineage implementation. [Conditional configuration](configs/finetune-conditional-tpe.json) · [HF workflow](docs/pretrained_models.md)

**Inference.** Nucleus filtering now stops when cumulative mass reaches the cutoff exactly. Development-time sampling diagnostics retain their normalized text metric. The final instruction evaluation uses one fixed greedy decode per prompt, with equality of the complete response bytes and EOS inside 32 generated tokens.

## Experimental results

### Search at matched training work

Across three search seeds and two training seeds, the seven arms started 396 configurations, produced 462 validation observations and spent 4,392 optimizer updates on 489,792 target tokens. The training kernel/loop counters totaled 9.67 s. The 42 study calls took 36.17 s, including search, validation, checkpoints and reports. Training work was matched on architecture, updates and input slots for eligible arms. Timings are host observations. [Full trajectories and seed pairs](examples/02-search/paired/comparison.json)

| Arm | Starts per seed pair | Updates | Mean best validation NLL | SD over six cells | Mean paired change from random | Median study seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid | 9 | 108 | 3.7999 | 0.0306 | −0.1495 | 0.70 |
| GP / EI | 9 | 108 | 3.8131 | 0.0312 | −0.1363 | 0.96 |
| Teaching TPE, 64 candidates | 9 | 108 | 3.8313 | 0.0414 | −0.1181 | 0.82 |
| Halving, matched updates | 12 | 108 | 3.9029 | 0.0449 | −0.0465 | 1.17 |
| Random | 9 | 108 | 3.9494 | 0.0714 | 0.0000 | 0.70 |
| Halving, matched starts | 9 | 84 | 3.9494 | 0.0714 | 0.0000 | 0.91 |
| Teaching TPE, one candidate | 9 | 108 | 3.9758 | 0.1057 | +0.0264 | 0.70 |

Nine-start halving retained the same validation winner as exhaustive training of those nine random proposals in all six cells. It saved 24 updates per cell, while the extra evaluations and checkpointing increased median wall time. Spending 108 updates on twelve starts improved two cells and tied four. Sampling just one candidate from TPE's good density removed the acquisition ranking and made mean performance slightly worse than random. These ablations use the same startup and training conditions as their paired controls. [Incumbent plot](examples/02-search/paired/trajectories.png)

The grid explicitly evaluated LR 0.01 and decay 0.0001, the best grid point for both training seeds. A continuous sampler has little probability of hitting an exact endpoint. The search space has only two dimensions and the horizon is twelve updates. The crossed design reuses training streams and grid outcomes repeat across search seeds. These observations support a conclusion about this particular short run. They provide limited evidence for method rankings at longer horizons or on larger models.

**Final language evaluation.** The protocol chose the eligible arm with the lowest mean validation loss, then took its winner at the predetermined anchor pair (search 11, training 23). Three fresh training seeds yielded test NLL 3.6995, 3.6701 and 3.7006. The mean was **3.6900**, sample SD **0.0173**. An independent clean run reproduced all decisions, trajectories, token/update counts and the complete final report. [Frozen selection](examples/02-search/paired/selection.json) · [Confirmation](examples/02-search/paired/final-test.json) · [Reproduction check](examples/reproduction.json)

### Transfer and task success

The notebook pretrained one base for 120 updates. Both adaptation modes selected their learning rate on validation at 60 updates. LoRA also tuned rank. The scratch control reused the chosen full-mode learning rate and the same supervised minibatch seed. [Control outputs](examples/03-finetuning/transfer-control.json)

| Model | Response validation NLL | Exact actions on 72 validation prompts |
| --- | ---: | ---: |
| Language base | 2.8374 | 0 |
| Full adaptation from scratch | 0.2063 | 35 |
| Full adaptation from pretrained base | 0.0379 | 71 |
| LoRA from the same base | 1.2426 | 5 |

Full adaptation used 84,576 trainable parameters. The selected rank-4 LoRA used 2,304. The shared language exposure helped this particular full run at its chosen LR. The scratch control did not receive a separate hyperparameter search. The four action rules were familiar across splits. Changing pretraining membership also changes the base weights, so the before/after validation values cannot isolate the size of the former leakage effect.

Validation selected full adaptation. On all 72 test triples, fresh runs produced **51, 66 and 64 correct actions** at seeds 101, 202 and 303. Mean response test NLL was **0.0648**, sample SD **0.0158**. All confirmations used the same base and test split. The seed variation in complete responses matters even when response-token loss is small. [Selection](examples/03-finetuning/selection.json) · [Per-seed test metrics](examples/03-finetuning/full/final-test.json)

### Practical integration

The conditional CLI study ran five full and three LoRA trials, with 192 updates in total. Its selected full trial reached validation NLL 0.2492. The independent offline HF demonstration pretrained a 23,104-parameter GPT-2 for 32 updates and ran six eight-update PEFT trials. The selected rank-4 adapter used 2,048 trainable parameters, achieved validation token NLL 3.2786 and test token NLL 3.2539 on 1,038 scored test tokens. This verifies local training, tuning, saving, reloading and scoring. The experiment did not measure large pretrained-model quality. [Conditional history](examples/06-tpe/conditional-training/events.json) · [HF evidence](examples/hf/tpe-lora/summary.json)

## Validation and delivery

The exact baseline, revised, CLI, wheel and packaging commands and their observed outcomes are recorded in the validation log. The core commands below ran with the project environment activated. [Full command record](VALIDATION.md)

```bash
python -m pytest -q
python -m ruff check src tests scripts
python scripts/execute_notebooks.py --engine inprocess --output-root notebook_output/release
llm-tuning compare --config configs/paired-cpu.json --output runs/paired-reproduction --finalize
python scripts/check_reproduction.py notebook_output/release/02-search/paired runs/paired-reproduction --output examples/reproduction.json
python scripts/package_project.py
```

The revised suite passed **106 tests**. All **85 code cells across seven notebooks** executed from clean state, with **24 embedded plots**. A wheel installed in a separate core-only environment reproduced the eight-trial scratch study at validation NLL **1.42328**. The source ZIP includes the selected tiny checkpoints and compact histories. Each member has a CRC and the project includes a SHA-256 manifest. [Test log](examples/test-results.txt) · [Wheel result](examples/wheel-smoke.json)

## Remaining high-value work

1. Repeat the preregistered comparison on a longer horizon and a second independent dataset. Treat the test split in this public teaching artifact as previously observed when designing a new benchmark.
2. Vary base-pretraining seeds, independently tune the scratch control and record action accuracy by status. This would distinguish base variability, training-budget effects and systematic action errors.
3. Measure peak memory and throughput for a licensed external checkpoint on a declared GPU. The current results cover CPU, a synthetic task and a locally trained HF model. Distributed PBT and large-model GPU training remain untested.
