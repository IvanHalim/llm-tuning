# Changelog

## 0.3.0 — cross-stage evaluation and paired experiments

- Preserved every instruction split and aligned the report corpus to its semantic groups. Verified base provenance for bundled adaptation and added greedy action accuracy.
- Connected conditional TPE to full/LoRA training and added shared fixed-budget and multi-fidelity policies to the local Hugging Face backend.
- Added paired real-training comparisons, locked validation selection, transfer and acquisition ablations, clean-kernel lessons and refreshed evidence.
- Matched eager float32 AdamW arithmetic and fixed nucleus filtering at an exact cumulative probability boundary.

## 0.2.0 — algorithm internals

- Added three substantial algorithm notebooks: optimizer foundations through AdamW; density estimation and TPE; successive halving, Hyperband, and PBT.
- Deepened existing notebooks with GP conditioning/EI derivations, LoRA gradients and initialization, temperature/entropy analysis, and a teaching-TPE comparison.
- Added six explicit NumPy optimizer rules and dense tensor ScratchAdamW with reference parity and resume checks.
- Added normalized Parzen estimators, independent-marginal TPE, and a one-level conditional TPE learning API.
- Added `method="tpe"` and `training.optimizer="scratch-adamw"` to the existing CPU workflow; retained Optuna and PyTorch defaults.
- Added numerical and integration tests, notebook/source consistency checks, a learning guide, and refreshed executed outputs.
- Existing study output directories must not be resumed across implementation versions; use new directories. Original small-model checkpoints remain loadable for inference.

## 0.1.0

Original project: small causal model, grid/random/GP/SH/Hyperband/PBT/Optuna experiments, full/LoRA adaptation, inference experiments, four notebooks, tests and measured examples.
