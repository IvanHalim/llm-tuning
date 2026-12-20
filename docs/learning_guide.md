# Understanding the algorithms

This edition addresses the difference between **using** an optimizer/sampler and understanding its internal computation. Start with notebook 05 for weight optimization, then 01 and 06 for hyperparameter optimization, and 07 for resource allocation. The original application notebooks remain useful for connecting the mathematics to actual training.

## Connect the derivations to pretrained adaptation

After lessons 03 and 04, install the HF extra for [08 · Supervised update](../notebooks/08_supervised_update.ipynb). Trace one assistant label into the logits, reproduce the long-prompt failure, and test one accumulated AdamW update on a tiny local fixture. Use the saved real-model curves to distinguish batch difficulty from validation evidence. [09 · Quality and cost](../notebooks/09_qa_quality_and_cost.ipynb) replays complete continuations, the two training seeds and the real validation-only search without fetching the checkpoint.

Follow [lesson 05](../notebooks/05_optimizers_from_scratch.ipynb) into `qa_engine.update`. Each microbatch contributes a loss sum divided by the same denominator. Clipping and the AdamW moment counter advance together at the effective-batch boundary. Follow [lesson 06](../notebooks/06_tpe_from_scratch.ipynb) into `qa_search.run_search`. Each real trial supplies a measured validation F1. Negating that number puts the best observations in the sampler's low-loss group. The later suggestions depend on those observations.

## Two nested optimization loops

A trial chooses settings such as learning rate, weight decay, batch size, or LoRA rank. Within the trial, backpropagation computes gradients and AdamW updates model weights. After training, validation loss becomes a new observation for GP/TPE or a ranking for resource allocation. Changing a search algorithm is different from changing the weight optimizer.

| Concept | Where it is derived and implemented | Key question to answer afterward |
| --- | --- | --- |
| Softmax cross-entropy and the chain rule | 05: analytic gradients, finite differences, autograd check | Where does the gradient come from? |
| SGD and momentum | 05: recurrences and a quadratic stability example | Why does curvature constrain the rate? |
| AdaGrad and RMSProp | 05: cumulative versus exponentially weighted squared gradients | What does per-coordinate adaptation remember? |
| Adam | 05: first/second moments, bias correction, numerical traces | Why divide by `1 - beta**t`? |
| AdamW | 05: zero-gradient example and full tensor implementation | Why isn't Adam with an L2 penalty equivalent? |
| Gradient accumulation/clipping/schedules | 05 plus training source | Which step count and loss denominator are correct? |
| Gaussian processes and EI | 01: block conditioning and integral check | What uncertainty is being modeled? |
| TPE | 06: density implementations and candidate inspection | Why maximize `log l - log g`? |
| Conditional spaces | 06: executable one-level tree | Why must inactive parameters be absent? |
| Successive halving/Hyperband | 07: code, budgets and a slow-starter counterexample | What is lost when a trial is pruned? |
| PBT | 07: optimizer-state inheritance and real lineage | Why aren't the final hyperparameters sufficient? |
| LoRA | 03: analytic factor gradients and zero initialization | How does learning begin when B is zero? |
| Decoding | 04: entropy and truncation mechanics | Which distribution actually generates the next token? |

## Implementations you can inspect

- `src/llm_tuning/optimizers.py`: six NumPy update rules plus `ScratchAdamW`, gradient helpers, and observable moment state.
- `src/llm_tuning/tpe.py`: Parzen components, normalization/sampling, category probabilities, product densities, good/bad splitting, independent and conditional TPE.
- `src/llm_tuning/bo.py`: GP/EI implementation.
- `src/llm_tuning/search.py`: resource schedules, Optuna and dispatch to flat or conditional TPE.
- `src/llm_tuning/study.py`: real PBT exchanges and the validation/finalization boundary.
- `src/llm_tuning/training.py`: real model training with the selected optimizer.

The notebook definition cells for optimizer/TPE/scheduler classes and functions match package code. `tests/test_notebook_source.py` checks that relationship. A notebook contains enough implementation to study the internals directly; the package is still the reusable, tested application implementation.

Editing a definition cell changes that notebook's local exercises. The application-level experiments call the installed package, so also change the corresponding source module when you want the trainer or CLI to use your modification. `scripts/build_deep_notebooks.py` rebuilds notebooks 05–07 from source and the authored explanations; it clears their outputs, which must then be regenerated with the notebook runner.

## Experiment safely and interpret honestly

The numerical checks are assertions: they fail if gradients, updates, density integrals, candidate choices, or accounting are wrong. The learning-curve plots are experiments, not assertions that a particular algorithm must win. Short toy comparisons and synthetic device text do not establish general LLM performance.

When you modify an algorithm, begin with its smallest correctness check. For AdamW, compare one update, then several updates including `None` gradients, then checkpoint resume. For TPE, check density normalization and sampling agreement before evaluating search quality. For a conditional space, inspect sampled keys before optimizing anything.

The teaching code deliberately excludes several production concerns. NumPy optimizer examples use one float64 array. ScratchAdamW supports dense real tensors and basic parameter groups, not fused or AMP variants. ConditionalTPE supports one selector layer, not an arbitrary graph; flat TPE assumes independent marginals. Those boundaries are stated in the notebooks and API docstrings.

## Run what you learned

```bash
# Teaching TPE proposes configurations; PyTorch AdamW trains them:
llm-tuning study --config configs/cpu-tpe.json --output runs/tpe

# Teaching TPE and the explicit tensor AdamW implementation together:
llm-tuning study --config configs/cpu-tpe-scratch-adamw.json --output runs/tpe-scratch

# Library implementation for comparison:
llm-tuning study --config configs/cpu-optuna.json --output runs/optuna
```

Use a fresh output directory when changing implementation/configuration. Do not use the test split to choose between methods. Run `configs/finetune-conditional-tpe.json` after the base pretraining command in the README to inspect active-only branch proposals from the same sampler.
