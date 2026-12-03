# Local pretrained causal language models

Install `python -m pip install -e ".[hf]"`. Supply a local Hugging Face `save_pretrained` directory containing a tokenizer, model config, and compatible causal language-model weights. Obtain model/data files separately under their licenses. This project does not choose or download a model on your behalf, execute remote model code, or redistribute third-party weights.

Copy `configs/hf-local.example.json`, change `model_path` to an existing directory, optionally set `corpus_path`, and run:

```bash
llm-tuning hf-study --config my-hf-config.json --output runs/hf
```

The model is reloaded from the same local base for every trial. `mode` is `full` or `lora`; `method` is `random` or `bayes`. Full mode searches learning rate. LoRA searches learning rate and rank, using `alpha = 2 * rank` and PEFT's `all-linear` targets by default. Override `target_modules` with model-appropriate names when necessary. No adapter tensors are shared between independent trials.

This adapter uses a direct token-weighted causal training loop rather than Transformers Trainer. It trains on response targets for prompt/response examples and full text for plain records. Context truncation is chunk based; there is no sequence packing across documents. The declared block size must fit the model's context. The model and optimizer must fit on one CPU/GPU. FP32/default loading is used; quantization, mixed precision, offloading, tensor parallelism, and QLoRA are not implemented.

Inspect `summary.json` and per-trial `metrics.json`. Each completed trial saves a reusable model or adapter plus tokenizer under `trials/<id>/model/`. LoRA output still requires the original base model. The study hashes the local base files and corpus to prevent accidental reuse after changing them. Completed trials are replayed from saved results; an interrupted HF trial restarts from its base.

When selection is fixed:

```bash
llm-tuning hf-study --config my-hf-config.json --output runs/hf --finalize
```

This evaluates the selected saved model/adapter on the test split and writes `final-test.json`. It does not retrain multiple seeds. Add a separate externally planned multi-seed experiment if you need stronger evidence.

The optional integration is tested offline using a small randomly initialized GPT-2 fixture and a local tokenizer, for both full and PEFT LoRA training, saving, reloading, and held-out scoring. That validates API/loop integration; it is **not** validation of a downloaded pretrained model's quality or GPU memory behavior. Tokenizer/model families can have different chat templates, position handling, supported module targets, and hardware needs. Start with a small compatible causal model and inspect actual labels and outputs.
