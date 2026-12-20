# Local Hugging Face causal language models

For an externally pretrained model, follow the [SmolLM2 workflow](../README.md#run-the-pretrained-comparison), [protocol](qa_protocol.md) and [model card](qa_model.md). That workflow verifies the native chat boundary and rejects examples that exceed its context budget. The `hf-study` exercise below retains the original chunker for compatibility. A response in a later block can lack the question or passage, as shown in [notebook 08](../notebooks/08_supervised_update.ipynb).

## A complete offline experiment

Install the HF extra alongside the core package. The following commands build a base on the bundled language training split, tune PEFT LoRA on instructions and score the selected adapter on the held-out instruction split.

```bash
python -m pip install -e ".[hf]"
python scripts/make_hf_demo.py --output runs/hf-base
llm-tuning hf-study --config configs/hf-demo-tpe.json --output runs/hf-tpe
llm-tuning hf-study --config configs/hf-demo-tpe.json --output runs/hf-tpe --finalize
```

The fixture has a fixed 259-symbol byte vocabulary, one 32-wide GPT-2 layer, four attention heads and a context of 64 tokens. The base learns for 32 updates with batches of four. Six LoRA trials receive eight updates each. The saved initial model, selected pretrained model and six adapter directories occupied about 0.6 MiB together on the validation machine. Allow several MiB of working disk plus the Python environment. One CPU core suffices. The tested environment and measured validation/test losses are in the release evidence. [Pretraining run](../examples/hf/pretrain/summary.json) · [Adapter trials](../examples/hf/tpe-lora/summary.json)

## Use an existing pretrained model

Copy `configs/hf-local.example.json` and set `model_path` to a local directory containing Transformers configuration, tokenizer and compatible causal-LM weights. Optionally set `corpus_path` to your split JSON. The loader uses local files with remote code disabled. External data acquisition, licensing and formatting belong to the dataset owner. External pretraining exposure is unknown unless you establish provenance separately.

`mode` is `full` or `lora`. Both tune learning rate. The LoRA mode additionally searches the configured ranks, with alpha equal to twice rank. The default PEFT target is `all-linear`. Choose appropriate module names for other model families. Tiny conditional mode search is a separate example. HF uses one declared adaptation mode per study.

| Setting | Effect |
| --- | --- |
| `method` | `grid`, `random`, `bayes`, teaching `tpe`, optional `optuna`, `successive-halving`, or `hyperband` |
| `seed`, `search_seed` | Weight/dropout and minibatch seed, and independent proposal seed. Omitting the search seed preserves the original shared-seed behavior |
| `steps`, `min_steps`, `eta` | Final cumulative update horizon, first resource budget and reduction factor |
| `trials`, `grid_points` | Number of starts for fixed-count policies. Grid enumerates the product, Hyperband determines its brackets |
| `task`, `corpus_path` | Bundled instructions by default, bundled language for base pretraining, or explicit splits |
| `batch_size`, `block_size`, `device` | Fixed batch, context within the pretrained model limit, and CPU or CUDA |

Each trial starts from the same local base. The loop predicts shifted targets and masks prompt/padding loss. It tokenizes the prompt and response separately. Serialize separators and chat templates appropriate to your model. Validation NLL sums loss over scored tokens and divides by their count. The optional final step reloads the selected full model or adapter and reports held-out token NLL. Other tokenizers can segment the same response differently.

## Resource use and recovery

The base, gradient buffers, optimizer and activations must fit on one device. A full FP32 AdamW run needs roughly 16 bytes per trainable parameter for weights, gradients and two moments, plus activations, temporary tensors and runtime memory. LoRA reduces trainable-state memory and still loads the base. Disk grows with saved candidates and rungs. Quantized training, offload, distributed PBT and GPU memory measurements are outside the demonstrated HF workflow.

Completed metrics are committed after their model or adapter and any continuation state have been saved. At promotion, the adapter reloads the previous rung with optimizer, Torch RNG and minibatch generator intact. Rerunning the same command replays completed metrics and repeats only uncommitted work. The current attempt and exception details appear under `trials/<id>/`. One process should write a given study directory. A different config, corpus, source version, numerical environment or base file digest requires a fresh output directory.

`report.html`, `trials.csv`, `events.json`, `manifest.json` and `summary.json` can be inspected directly. Each final model or adapter is under `trials/<id>/model`. Loading a PEFT adapter also requires its original base. The single-checkpoint final score describes this selected model on this split. [Implementation](../src/llm_tuning/hf.py) · [Interruption and continuation tests](../tests/test_hf_cli.py)
