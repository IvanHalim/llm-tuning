# Both fits improved short answers. The lead changed with the seed.

On 64 project-held-out questions from **public SQuAD 1.1 development**, full tuning gained 34.49 F1 points and rank-8 LoRA gained 32.28 over unchanged SmolLM2-135M-Instruct at training seed 23. Full tuning led LoRA by 2.20 points. With the same settings at seed 101, LoRA led by 1.76. The clearest tradeoff here is LoRA's smaller training footprint. The answer scores give no stable winner between methods.

[Protocol fixed before comparison](qa_protocol.md) · [Validation lock](../examples/qa/selection.json) · [Paired results and slices](../examples/qa/summary.json) · [Raw answers](../examples/qa/final) · [Executed walkthrough](../notebooks/09_qa_quality_and_cost.ipynb)

## One greedy answer per question

The same 64 questions cover 62 passages and 30 articles. Each arm generated from the complete passage and question. EM and token F1 use the best match among all accepted references. NLL and perplexity use 361 tokens from the first references including end-of-turn. Lower NLL is better. No answer was empty.

| Arm | Seed | EM % | F1 | Δ F1 vs base | NLL | Perplexity | 16-token stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | — | 0.00 | 17.39 | — | 2.7659 | 15.89 | 55 |
| Full | 23 | 39.0625 | 51.88 | +34.49 | 0.7727 | 2.17 | 2 |
| LoRA | 23 | 40.625 | 49.68 | +32.28 | 0.7711 | 2.16 | 2 |
| Full | 101 | 50.00 | 62.01 | +44.62 | 0.7478 | 2.11 | 6 |
| LoRA | 101 | 51.5625 | 63.77 | +46.38 | 0.7599 | 2.14 | 1 |

At seed 23, full won 8 question-level F1 comparisons against LoRA, tied 51 and lost 5. At seed 101 it won 6, tied 49 and lost 9. LoRA had one extra exact match on each seed. At both seeds, the method with lower response NLL had lower generated F1. The differences between seeds exceed the differences between methods. Two fits share the same questions and provide little information about the distribution over seeds. The repeated articles also limit conclusions about sampling uncertainty.

**What improved?** On the first fixed ID (`56e0d9e0231d4119001ac43c`), the base included the correct year, 1887, inside a sentence. Full returned just the year. LoRA returned 1888 at seed 23 and 1887 at seed 101. Shorter answers can improve overlap and still be factually wrong. The base exhausted its length limit 55 times, so part of the gain is adherence to the short-answer format. There was no substring extraction or post-hoc answer repair. [Scoring rules](qa_scoring.md)

| Fixed slice | Questions | Base F1 | Full F1, 23 | LoRA F1, 23 |
| --- | ---: | ---: | ---: | ---: |
| Prefix ≤192 | 18 | 22.85 | 58.83 | 54.01 |
| Prefix >192 | 46 | 15.26 | 49.16 | 47.98 |
| First answer ≤3 subwords | 27 | 16.95 | 49.10 | 41.98 |
| First answer >3 subwords | 37 | 17.72 | 53.91 | 55.30 |

## Validation chose the higher learning rate in each pair

These measurements use 40 validation questions across 33 training-source articles withheld from fitting. Response NLL pools 201 first-reference tokens including end-of-turn. A length stop means the model used all 16 tokens without an end marker.

| Trial | LR | EM % | F1 | NLL | Length stops |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | — | 0.0 | 11.66 | 2.9180 | 31 |
| Full 0 | 1e-5 | 27.5 | 38.14 | 1.0365 | 0 |
| **Full 1** | **3e-5** | **35.0** | **47.80** | **0.9247** | **1** |
| LoRA 0 | 3e-4 | 27.5 | 35.51 | 1.2180 | 0 |
| **LoRA 1** | **1e-3** | **35.0** | **43.81** | **0.9767** | **0** |
| Full repeat, seed 101 | 3e-5 | 30.0 | 44.74 | 0.9019 | 4 |
| LoRA repeat, seed 101 | 1e-3 | 35.0 | 42.14 | 0.9093 | 0 |

Both repeat fits lowered validation NLL while their generated F1 fell relative to seed 23. A better likelihood on the first reference does not guarantee a better greedy response. The [decision](../examples/qa/selection.json) used only seed 23 validation F1 within each mode. Two rates give each mode the same number of attempts, but the ranges and difficulty of each search differ. Neither comparison measures convergence.

## What the runs cost

Four CPU threads on an Apple M1, FP32, one epoch, 32 AdamW updates per fit. Each fit processed the same 128 questions and 28,258 nonpadding input tokens, including prior answer tokens, and scored 792 targets. Seed 23 used 31,528 slots with padding. At seed 101 the reshuffle used 31,280 slots. The base had 134,515,008 parameters, with no updates. LoRA had 134,975,808 including the two factors in each of 60 projections.

| Fit | Trainable | Train s | Input tokens/s | Peak RSS GB | Checkpoint MB | Save s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full 0 | 134,515,008 | 62.40 | 453 | 3.98 | 538.09 | 1.11 |
| Full 1 | 134,515,008 | 59.41 | 476 | 3.97 | 538.09 | 1.05 |
| LoRA 0 | 460,800 | 45.29 | 624 | 1.81 | 1.87 | 0.06 |
| LoRA 1 | 460,800 | 46.67 | 605 | 1.81 | 1.87 | 0.07 |
| Full 101 | 134,515,008 | 77.74 | 364 | 3.89 | 538.09 | 1.24 |
| LoRA 101 | 460,800 | 81.46 | 347 | 1.85 | 1.87 | 0.11 |

The full checkpoint was about 289 times the size of the saved adapter. It also needs the unchanged base at inference. Peak RSS here is the process high-water mark through the training loop before the last save, including loading, warmup and recovery writes. GB and MB are decimal. Save time includes intermediate and final serialization. Throughput divides nonpadding input tokens by synchronized training seconds. Loading, one warmup forward, response scoring, generation, and serialization are timed separately in the [training logs](../examples/qa/training) and [validation reports](../examples/qa/validation).

The four candidates plus unchanged validation cost 326.85 s of elapsed worker calls including subprocess startup. The repeat fits with validation added 233.44 s. Training alone took 372.98 s for 192 updates and 4,752 targets across all six fits. These timings are observations on a shared laptop. Notebook verification and the quick run overlapped parts of the repeats and evaluation. LoRA was faster at seed 23 and slower in the repeat. Do not infer a fixed speedup from the smaller number of updated weights.

[Training-only pilot](../examples/qa/pilot.json) · [CPU batch check](../examples/qa/batch-check-cpu.json) · [MPS limitation](../examples/qa/batch-check-mps.json). CPU single and batched decoding agreed on eight training questions. MPS training succeeded. Native generation failed on integer `torch.isin` with macOS 13.4. An experimental cached workaround also failed in Metal matrix multiplication. All comparative results use CPU. CUDA, quantization and the optional 192-update profile were not measured.

### Reload and final assessment

All four selected fits reproduced each validation token sequence, decoded string and aggregate loss in fresh processes. The [verification lock](../examples/qa/verified.json) precedes final scoring. Replaying validation took 133.18 worker seconds. The five final workers took another 317.46 seconds including 104.24 for NLL and 193.20 for generation. Across initial training/validation, reload checks and final scoring, workers recorded 1,002.41 seconds (16.7 minutes). The successful primary workflow took about 17.2 minutes including process overhead. This excludes acquisition, preparation, pilots and the separate smoke and search runs.

After reproduction, the two seed-23 selections are in `runs/qa-primary/trials/full-1/model/` and `runs/qa-primary/trials/lora-1/model/`. The repeats are in the corresponding `full-101/model/` and `lora-101/model/` directories. The adapter requires `runs/qa-source/model/`, which also provides the tokenizer. These directories stay local. The [compact evidence](../examples/qa) preserves the hashes, resource counts and complete continuations. [Commands](../README.md#run-the-pretrained-comparison)

## Short validation-only search

At a separate eight-update budget on 32 training and 24 validation questions, both methods started with the same four measured LoRA fits. The best was rank 8 at LR 0.001271 and F1 32.64. Teaching TPE placed that trial in the good group and selected rank 8 at LR 0.001604. Its 36.81 F1 joined the good group for the next proposal, rank 8 at LR 0.001663, which tied. Both subsequent random draws fell below the starting incumbent. [Trials and density ratios](../examples/qa-search/search.json)

| Updates charged per policy | Random best F1 | Random s | TPE best F1 | TPE s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 32.64 | 214.94 | 32.64 | 214.94 |
| 40 | 32.64 | 275.63 | 36.81 | 264.68 |
| 48 | 32.64 | 333.16 | 36.81 | 304.85 |

Each total includes proposal time and elapsed training/validation calls. The four shared trials ran once, for 64 actual updates over eight fits. Training took 197.11 seconds and worker calls including validation took 423.03 seconds before proposal overhead. Part of this overlapped final evaluation. These two adaptive decisions at one proposal seed illustrate the sampler. They cannot establish that TPE is generally better or faster.

The study supports a short-answer gain for this model and filtered sample. The sample favors shorter passages, and upstream exposure remains unknown. Neither retention outside SQuAD nor a larger-model scaling claim follows from these results. Once inspected, these final IDs are exposed for any redesigned study.
