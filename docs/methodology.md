# Experimental methodology

## Objective by workflow

The [QA protocol](qa_protocol.md) uses the highest generated-answer validation F1. EM, first-reference response NLL and lexical trial ID break ties in that order. The optional QA TPE search minimizes negative F1. A lower response loss can coexist with a wrong greedy answer. [Scoring and paired differences](qa_scoring.md)

## Tiny and local HF studies

A training configuration is evaluated by validation negative log-likelihood (NLL) after a specified cumulative number of AdamW updates. Lower is better. Perplexity is `exp(NLL)` for the same tokenizer and target selection; response-only perplexity and full-text perplexity are different objectives and must not be compared as if identical.

For supervised instruction examples, only response bytes and EOS contribute to the loss. Prompt bytes remain available as causal context. Right padding is ignored. Gradients across accumulated microbatches are normalized by the **total number of nonmasked target tokens**, rather than averaging unequal microbatch means.

The tokenizer maps UTF-8 bytes to 256 fixed IDs, plus PAD/BOS/EOS. Each document is chunked separately. Chunks retain the byte immediately preceding their first target as an input, but not earlier context. Every target is counted once. The byte model has limited linguistic efficiency and is deliberately inspectable.

## Search methods

| Method | Decision rule | Specific implementation limits |
| --- | --- | --- |
| Grid | Cartesian product of evenly/log-spaced numeric values and all choices | Evaluates the entire grid; trial count ignored |
| Random | Independent samples from declared priors | Uniform/log-uniform numerical priors; uniform categories |
| GP Bayesian | Choose maximum expected improvement from a random candidate pool | RBF kernel, fixed length scale 0.35, standardized-output noise variance 1e-4, 256 candidates, 4 startup trials |
| Successive halving | Rank at common rung, keep `ceil(n/eta)`, continue survivors | Cumulative optimizer updates; at least one survivor |
| Hyperband | Multiple SH brackets balancing breadth and initial resource | Integer budgets, final rung forced to exact maximum; ceil survivor rounding |
| PBT | Train a population; bottom quarter copies a top-half donor, mutate LR/weight decay by 0.8 or 1.2 | Synchronous, one process, fixed architecture, mutation clipped to bounds; not the asynchronous distributed paper implementation |
| Teaching TPE | Split losses, fit bounded independent marginals, sample from good density, maximize log density ratio | Four startup trials, 64 candidates, good fraction 0.25; explicit uniform prior, local bandwidth floor; not Optuna-equivalent |
| Optuna TPE | Optuna's density-based sequential suggestions | Four startup trials, serial execution, no pruning in this comparator |

The GP works in normalized input coordinates. Log dimensions are transformed before normalization. Categories use one-hot features; they are not assigned arbitrary numerical distances. The GP uses flat spaces and fixed kernel settings. GP posterior standard deviation is model uncertainty, not a calibrated confidence interval on LLM quality. The simple EI acquisition uses the best noisy observed value and can overexploit noise.

For minimization, with improvement `I = best - mu - xi`,

`EI = I * Phi(I / sigma) + sigma * phi(I / sigma)`.

At zero variance, use `max(I, 0)`. Cholesky solves avoid explicit covariance inversion; a small diagonal jitter keeps duplicate observations numerically stable.

## Fair resource comparisons

An update budget is not a universal compute budget. Changes in width, layers, batch size, accumulation, and target masking change work per update. Record:

- `optimizer_updates`: sum of additional optimizer updates actually represented in completed events;
- `target_tokens`: supervised targets processed, including repeated sampling;
- `input_slots`: batch × context tokens processed, including padding;
- `train_seconds`: observed training time, excluding evaluation/checkpoint I/O;
- `evaluation_and_run_seconds`: elapsed time around the current rung call, including checkpoint writes and final validation, excluding initial model load.

Exact wall time varies with hardware and load. The notebooks compare both quality and measured cost, and explicitly avoid declaring a universal winner. Search overhead, evaluation, model construction, and checkpoint I/O matter in real deployment; the recorded training time alone is not total job wall time. A resumed call's elapsed time also does not include work before an interruption. PBT discarded partial-round work is not recoverable in committed cost counters; interrupted runs are inappropriate for exact wall-time comparisons.

Partial-budget losses are useful for pruning, but **only final-budget states can win**. All partial trials retain the same final learning-rate schedule horizon. A promoted trial restores its optimizer/RNG and continues; it is not restarted from scratch. An unpromising early learning curve can still become good later, so pruning is a heuristic.

## Seeds, selection, and the test set

Search uses one fixed training seed by default (common initialization/minibatch stream where architecture allows). Search randomness uses a separate NumPy seed. PBT workers have distinct training RNG streams. Confirmation uses independent seeds to estimate initialization/training variation.

Do not inspect test data to choose the search method, hyperparameters, decoding configuration, or reporting metric. `study` does not tokenize or evaluate test records. `finalize` fixes the winner, retrains it for the same final budget, and evaluates test records. The reported SD is across a few seeds on **one fixed split**, not a claim about population uncertainty. Choosing between methods after seeing their final test scores would invalidate that held-out interpretation.

PBT returns a schedule plus inherited weights/optimizer state. Finalization evaluates the actual winning checkpoint and deliberately does not pretend that retraining only its final LR recreates its trajectory. Confirmation costs are separate from search costs. The bundled synthetic datasets share grammar/templates across splits; they test held-out combinations, not open-domain generalization.

## Paired comparison and confirmation

The paired CPU config fixes a 24-wide, one-layer decoder, four blocks of 32 input slots per update and a 12-update cosine horizon. Search seeds 11, 29, 47 cross training seeds 23 and 41. The same training seed fixes the initial weights, dropout and minibatch sequence for each static configuration. GP and random share startup points. TPE uses its own prior sampler. Grid has no search randomness, so its three repeats within each training seed duplicate the same result.

Nine full trials cost 108 updates and 13,824 input slots. Nine-start halving costs 9×6 + 5×6 = 84 updates. Twelve-start halving costs 12×6 + 6×6 = 108. All scheduled observations count toward the budget. Only full-horizon observations can improve the incumbent. Input slots measure rectangular model work at this fixed architecture. Actual nonpadding targets, evaluation costs and wall time can still differ.

The one-candidate TPE ablation samples the good density but cannot rank competing draws. The 64-candidate run has the same startup observations and can use the ratio to choose among draws. The two halving arms test pruning at fixed starts and the effect of reinvesting saved updates in additional starts. Each paired delta subtracts random search on the same seed pair. Plotted medians and quartiles describe these six crossed cells. They give no independent-sample confidence interval.

The eligible arms and seed lists live in the protocol before training. The lowest mean full-budget validation NLL wins, with arm name breaking ties. Configuration selection uses the first predefined seed pair, with trial ID breaking ties. After writing this decision, explicit finalization reruns that configuration at seeds 101, 202 and 303 and scores the fixed test documents. Notebook 03 separately prespecifies a full/LoRA comparison on the instruction task. Confirmation compute is excluded from search costs. [Paired protocol](../configs/paired-cpu.json)

## Resume contracts

Tiny-model checkpoints store model, optimizer, step count, per-worker CPU/CUDA RNG, minibatch generator, counters, and history. The study verifies the data, configuration, base checkpoint bytes, source-code digest, and relevant numerical package versions before reusing results. A completed pretraining run does not rewrite its checkpoint merely on rerun. Use the same project root and relative path conventions when resuming.

Grid/random/GP/teaching-TPE/SH/Hyperband/Optuna reconstruct their deterministic serial decisions and reuse completed metrics. Incomplete trials continue from the latest periodic checkpoint. Optuna sampler state is recovered by deterministic replay, not by assuming a database restores its RNG. PBT commits all population checkpoints as a round transaction; it resumes from the last completed round. Mid-round work can be repeated. The HF adapter replays completed observations. A promoted trial reloads its last committed model or adapter plus optimizer, minibatch generator and Torch RNG. An interrupted rung repeats from the last committed rung or the base.

A numerical divergence is saved as a failure and stops the tiny-model study. It is not silently turned into a fabricated loss or a successful trial. Correct the cause, then resume only if data/configuration remain the same; otherwise use a new output directory. One process per output directory is required. Reproducibility across different CPU/GPU kernels and package versions is not guaranteed.

## Inference evaluation

Decoding is separate from teacher-forced training loss. Temperature scales logits; top-k restricts candidates; top-p retains the smallest sorted prefix reaching the target probability mass (including the crossing token). Temperature zero means greedy decoding and ignores the sampling filters. PAD/BOS are never generated.

Generation scores use validation prompt/response examples and exact string match after whitespace-edge/case normalization. Distinct bigrams are a diversity diagnostic, not factuality, coherence, safety, or task correctness. The small model may score zero exact matches after short training; report that honestly.

Benchmarks use the same prompt, fixed generated lengths, warmup, multiple repetitions, and CUDA synchronization if relevant. EOS stopping is disabled for timing parity. Results measure this eager implementation, including Python loop overhead and context recomputation. There is no KV cache or cross-request serving. CUDA peak allocation is reported for the final measured repetition; CPU RSS/peak allocation is not estimated.

## Learning implementations

`optimizers.py` provides NumPy SGD, momentum, AdaGrad, RMSProp, Adam, and AdamW, with state traces. All use float64 arrays for small educational experiments. The dense tensor `ScratchAdamW` can be selected in the real tiny-model trainer. Its per-parameter moments, bias correction, epsilon placement, skipped-gradient semantics, parameter groups, and checkpoint state are checked against PyTorch or exact resume tests. It does not implement fused/foreach kernels, AMSGrad, sparse/complex gradients, or AMP optimizer integration. The HF adapter still uses PyTorch AdamW.

`tpe.py` provides truncated-Gaussian/uniform mixtures for normalized continuous dimensions and smoothed masses for categories or small non-log integer domains. Densities and samples use the same truncated distribution. The log-coordinate Jacobian cancels between the two group densities; `ProductDensity.log_prob` is explicitly defined in transformed coordinates. Its independent marginals do not model arbitrary interactions. Tied losses are split stably by observation order and do not constitute quality evidence.

`ConditionalTPE` supports one categorical root with branch-specific children. Inactive fields are omitted, and empty branches use the prior. The tiny CLI uses the same class when a study space declares a full/LoRA selector and branches. Nested conditional graphs, multivariate TPE, constrained/multiobjective acquisition, and Optuna-equivalent sampling are not implemented. Log-integer domains and integer ranges over 256 values are rejected explicitly.

Notebook 06's multi-seed synthetic comparison uses Optuna with `multivariate=False` to make the independent-marginal assumption explicit. The ordinary `optuna` study preserves its library defaults. Either comparison still differs in density-fitting heuristics and should not be interpreted as an exact implementation-equivalence test.
