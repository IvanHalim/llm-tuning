# SQuAD 1.1 adaptation protocol · 20 December 2026

Frozen after a training-only pilot and before ranking candidates. The study asks whether adapting one small chat model improves the complete short answer under greedy decoding. The [primary JSON](../configs/qa-primary.json) fixes the values below. No reference-dependent window, cleanup, stopping decision or prompt revision is allowed.

## Materials and splits

Use [Hugging Face SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` with the accompanying tokenizer. Use the publisher's [train](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json) and [public development](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json) files. The project-held-out assessment is drawn from public development data. The official hidden test is never used.

Rank normalized training titles by seeded hash, reserving one fifth for validation. Rank question IDs by stable hash with split seed 1804. Remove duplicate pairs and cross-pool title, context and near-context overlap before sampling. Use the first 128/40/64 eligible train/validation/final IDs. Record exclusions and lock all ID lists, settings and split hashes at preparation. [Detailed rules](qa_data.md)

The sole user message is the following text, with raw fields substituted.

```text
Passage:
{context}

Question: {question}
Answer with a short phrase copied from the passage. Give only the answer.
```

Use the native default system message, user turn and assistant generation prefix. Require the same token prefix in the joint answer serialization. Keep the entire passage. Reject inputs that cannot reserve 16 generated tokens or fit the first reference and end-of-turn within 320 tokens. Mask all prompt and padding positions. For supervised training and response NLL use the first listed answer through end-of-turn. Sum losses and divide by supervised token count.

## Budget and decision

Three training-only pilot updates on 12 examples per mode and device used the first rate for each mode. CPU full/LoRA took 5.00/3.19 s and Metal took 10.09/4.05 s, excluding loading, warmup and saving. On CPU full peak RSS reached 3.63 GB, its recovery state 1.61 GB and checkpoint 538 MB. LoRA needed 1.69 GB RSS, 5.68 MB recovery and 1.87 MB saved. Choose CPU FP32, four Torch threads, one epoch of 32 updates, checkpoint after update 16, no early stopping. Use fresh processes and the immutable base. Seed 23 controls training, with a shuffled permutation from a separate generator at seed + 1. Two microbatches of two per update, a shared supervised-token denominator, global norm clipping at 1, AdamW with betas (0.9, 0.999), epsilon 1e-8, matrix decay 0.01, no vector decay, constant LR, no AMP.

| Arm | Learning rates | Trainable tensors |
| --- | --- | --- |
| Unchanged | None | None |
| Full | 1e-5, 3e-5 | All |
| LoRA | 3e-4, 1e-3 | q_proj and v_proj adapters, rank 8, alpha 16, dropout 0 |

Score every validation ID with one greedy answer, batch size eight, end-of-turn or 16 new tokens. Use complete continuations, maximum over all references, v1.1 EM and token F1 in points. Maximize validation F1 within each mode, breaking ties by higher EM, lower NLL, then lexical trial ID. Use the last update only. Lock winners, then repeat each at seed 101 with the same settings and horizon. This changes order and initialization where applicable. No seed selection. Verify selected weights by fresh-process validation replay (identical token IDs and NLL absolute tolerance 1e-5). Reload each arm for the final IDs, score exactly once per checkpoint and retain results. Report the original seed and repeat separately. Per-arm comparisons use paired IDs. Show support by prefix length (cut 192) and first-answer token length excluding end-of-turn (cut 3). No independent-question uncertainty assumption.

## Other profiles

[Quick](../configs/qa-quick.json) runs two updates and smaller, nested splits to test execution **after** the primary lock. [Full](../configs/qa-full.json) is an opt-in 192-update extension with larger samples and two repeat seeds. Overlapping final questions are exposed for later redesign. [Search](../configs/qa-search.json) is a separate illustrative validation-only experiment, fixed before comparison. Compare random and teaching TPE over log-uniform LR [1e-4, 2e-3] and uniform ranks 4 or 8, alpha always twice rank. Use the same four prior draws and measurements, then two independent proposals per policy. Proposal seed 37 differs from training seed 23. Each trial uses 8 updates on 32 examples and 24 validation questions. Minimize negative F1. Reuse no optimizer state. Charge both policies the shared starts, with six logical trials each, eight physical runs combined. Charge proposal, training, loading, validation and saving time. No final evaluation for this search.

This study tests downstream separation only. External pretraining exposure to Wikipedia or SQuAD is unknown. The one-epoch comparison does not establish convergence, general model quality, retention, or scaling behavior.
