# SmolLM2-135M-Instruct model card for this experiment

## Identity and permitted use

[Hugging Face Smol Models Research](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) released this English instruction model under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). On 20 December 2026 we acquired the [pinned snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). The original model card stays with the local snapshot. The ZIP contains neither those weights nor adaptations. See the separate [SQuAD attribution and CC BY-SA terms](qa_data.md) for selected IDs, titles and reference answers. The package code retains its MIT license.

The download contains BF16 safetensors with 134,515,008 parameters. The upstream LFS SHA-256 and downloaded digest agreed (`5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`). The [source pins](../src/llm_tuning/qa_source.py) and [run manifest](../examples/qa/manifest.json) list all nine SHA-256 values, URLs, licenses and acquisition date. Acquisition skips existing files and rejects any mismatches. The QA loaders require local files with remote code disabled. No substitutions, custom kernels or external inference endpoints are used.

## What changes during adaptation

The configuration uses Transformers' built-in LlamaForCausalLM. It has 30 decoder layers, width 576, 9 query heads, 3 key/value heads, a 49,152-token vocabulary and tied input and output embeddings. The checkpoint permits 8,192 positions. The experiment deliberately limits context to 320 for local computation. The tokenizer uses start ID 1 and end-of-turn ID 2, which also serves as PAD. Its [chat template](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer_config.json) adds a default system message. The exact string travels with the study manifest.

Full tuning updates all weights in FP32. Rank-8 PEFT LoRA updates A and B in 60 attention projections. In each layer, the query matrix has shape 576 × 576 and the value matrix 192 × 576. This adds 30 × 8 × (576 + 576 + 192 + 576) = 460,800 trainable parameters. The scale is 16/8 = 2. All other weights stay frozen. The loop checks that only adapter parameters are trainable, that gradients reach them, and that frozen weights have no gradients. The local fixture also compares frozen values before and after an update.

Greedy answers can be incomplete, irrelevant or incorrect. Exposure to Wikipedia, SQuAD or similar instructions in upstream training has not been ruled out. This narrow downstream study provides no evidence about general-purpose retention, deployment safety or frontier scaling.

## Local storage and recovery

Keep one writer per study. Reserve about 6 GB of free disk beyond the Python environment for the primary study, including the verified source, selected seed repeats and headroom for atomic writes. A full FP32 recovery file is about 1.61 GB. Its replacement briefly needs space for both. The model directory, both dataset JSONs and all trial state stay under ignored `runs/` paths. The search profile retains only small adapters. Never place output inside the source.

The [worker](../src/llm_tuning/qa_worker.py) reloads each candidate from scratch. The [engine](../src/llm_tuning/qa_engine.py) atomically saves trainable parameters, optimizer, permutation tail, generator, Torch CPU/device RNG and the complete update history at intermediate boundaries. FP32 with constant LR needs no scaler or scheduler. A failure writes a status and failure record. A repeated command can redo uncommitted work. A successful training metric includes hashes of the completed model directory. The primary workflow removes losing models after selection and keeps their histories and validation generations. Changing a source file, prepared split, config, numerical environment or selected checkpoint can prevent continuation. Start a new directory for a new protocol.

The tokenizer always comes from the pinned source. An adapter needs that exact base. At finalization, check file hashes and rerun validation in a new process for each selected fit. Compare per-question token sequences and decoded text exactly and NLL within 1e-5 nats per target. A mismatch stops the workflow. Start a separate process for each final arm. No cross-device numerical equivalence is assumed.
