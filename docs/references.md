# References

Primary sources consulted for implementation and scope on 3 December 2026:

- [Bergstra & Bengio, Random Search for Hyper-Parameter Optimization (2012)](https://jmlr.org/papers/v13/bergstra12a.html): rationale for random search as a serious baseline.
- [Li et al., Hyperband](https://arxiv.org/abs/1603.06560): adaptive allocation across successive-halving brackets. This project uses explicit integer/ceil rounding documented in methodology.
- [Jaderberg et al., Population Based Training of Neural Networks](https://arxiv.org/abs/1711.09846): exploit/explore and learned hyperparameter schedules. This project's implementation is synchronous and serial.
- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685): frozen base weights plus low-rank trainable updates. This project's tiny-model adapter targets attention projections only.
- [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html): causal masks and explicit evaluation-time dropout disabling.
- [Optuna TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html): optional serial TPE comparison.
- [Hugging Face PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora): optional pretrained-model adapters and target-module configuration.

The Gaussian-process/expected-improvement implementation is a compact teaching formulation, with its complete equations and independent conditioning checks in notebook 01 and the test suite. No benchmark speedup or model-quality result from the papers is claimed as a result of this project.

## Algorithm-internals additions (4 December 2026)

- [Kingma & Ba, Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980): moving moments and bias correction.
- [Loshchilov & Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): distinguish adaptive L2 regularization from AdamW decay.
- [Bergstra et al., Algorithms for Hyper-Parameter Optimization](https://papers.nips.cc/paper_files/paper/2011/file/86e8f7ab32cfd12577bc2619bc635690-Paper.pdf): conditional density modeling and threshold-EI formulation for TPE.
- [PyTorch AdamW API](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html): reference optimizer behavior for parity checks.

The notebook derivations, examples, tests, and teaching implementations are original. The teaching TPE has explicitly documented choices and limitations rather than claiming to reproduce all implementation details of a paper or library.
