# v0.4.0 validation · 20 December 2026

[Findings](docs/qa_findings.md) · [Verification evidence](examples/qa/verification.json) · [Reproduction guide](README.md) · [Prior validation](#validation-record--5-december-2026)

Baseline `5af5237ad2f3bcdf5c81f3a61b70ed1bc2b9d256` was clean. The original suite passed 106 tests. The release ran on an Apple M1 with 16 GiB RAM, macOS 13.4, CPython 3.12.16, Torch 2.6.0, Transformers 4.57.6 and PEFT 0.22.0. The [tested versions](requirements-tested.txt) match the local noneditable dependency list.

## Acquisition and pilot

The model metadata API reported a public Apache-2.0 Llama checkpoint and a 269,060,552-byte safetensors file. An explicit HTTPS fetch staged the seven pinned model files and both publisher JSONs before the acquisition CLI was written. The command below verifies existing files or downloads missing files. We also checked its HTTPS path on the pinned model config and tested rejection of corrupt downloads.

```bash
python -m pip install -c requirements-tested.txt -e ".[learn,dev,optuna,hf]"
python -m pip check
llm-tuning qa-acquire
export HF_HUB_OFFLINE=1
llm-tuning qa-prepare --config configs/qa-primary.json --output runs/qa-primary
llm-tuning qa-pilot --study runs/qa-primary
llm-tuning qa-train --study runs/qa-primary
llm-tuning qa-evaluate --study runs/qa-primary
python scripts/export_qa.py --study runs/qa-primary --output examples/qa
llm-tuning qa-rescore --study examples/qa
```

The [pilot](examples/qa/pilot.json) called the same trainer directly before comparative scoring, three updates per mode and device with checkpoint interval two. The packaged pilot reproduces this on the configured device. All four pilots used the primary training hash. CPU FP32 was faster here in both modes. MPS was visible only outside the sandbox. MPS training and recovery writes ran, while native HF generation failed on integer `torch.isin` before scoring. An exploratory cached workaround also failed, so these runs do not validate MPS inference or resumed MPS trajectories. [Diagnostics](examples/qa/batch-check-mps.json) · [CPU single versus batch](examples/qa/batch-check-cpu.json)

The initial sandboxed four-thread CPU worker exited before scoring because OpenMP could not open shared memory. Repeating the unchanged offline commands with shared memory available worked. No failed trial received a score. All comparative fits used four Torch CPU threads and independent processes. Candidate workers ran sequentially. Some verification, repeat fits, the quick workflow, replays and the separate search overlapped on this machine. Elapsed worker times reflect actual host load. They cannot be summed across workflows to infer wall time for the entire release.

## Other profiles and scoring

```bash
llm-tuning qa-prepare --config configs/qa-quick.json --output runs/qa-quick
llm-tuning qa-train --study runs/qa-quick
llm-tuning qa-evaluate --study runs/qa-quick
python scripts/export_qa.py --study runs/qa-quick --output examples/qa-quick

llm-tuning qa-prepare --config configs/qa-full.json --output runs/qa-full
llm-tuning qa-prepare --config configs/qa-search.json --output runs/qa-search
llm-tuning qa-search --study runs/qa-search
python scripts/export_qa.py --study runs/qa-search --output examples/qa-search
```

The two-update quick smoke completed after locking the primary choice. The nested questions provide no additional independent quality estimate. The larger 768/160/256 split prepared successfully. Its 192-update training budget remains unmeasured. CUDA was unavailable. No submissions, hosted jobs or weight publication occurred.

## Measured checks

All 163 tests passed locally with two PEFT GPT-2 Conv1D warnings. Ruff and dependency checks passed. The nine lessons ran independently with 105 code cells and 27 plots. Lesson 08 checked gradient and token accounting on a small local fixture and plotted the four measured training curves. Lesson 09 replayed final predictions, both seeds and the real TPE proposals. The original tests for notebook/package source agreement remain enabled.

The four selected fits reproduced all 160 validation continuations on reload and their aggregate NLL exactly. The five final reports cover 320 generated answers (64 per checkpoint). The released evidence spans 830 validation and final continuations across the primary, quick and search profiles. We ran the [upstream checker](docs/qa_scoring.md#upstream-parity) against all 28 report files and 182 hand-checkable cases. The largest absolute difference in aggregate EM or F1 was 1.43 × 10⁻¹⁴ points or less. To repeat after obtaining the reviewed evaluator, run the following from a shell with brace expansion.

```bash
python scripts/check_qa_scorer.py runs/evaluate-v1.1.py examples/qa/{validation,final}/*.json examples/qa-quick/{validation,final}/*.json examples/qa-search/validation/*.json
```

## Regression checks

```bash
HF_HUB_OFFLINE=1 python -m pytest -q
python -m ruff check src tests scripts
HF_HUB_OFFLINE=1 python scripts/execute_notebooks.py --engine inprocess --only 01 02 03 04 05 06 07
HF_HUB_OFFLINE=1 python scripts/execute_notebooks.py --engine inprocess --only 08
HF_HUB_OFFLINE=1 python scripts/execute_notebooks.py --engine inprocess --only 09
```

Lessons 01–07 were run from a separate copy containing only those seven notebooks. Their original executed files and historical artifacts remain intact. Each source matched its delivered copy. All 42 legacy paired cells reproduced the same proposals, scores, trajectories and costs in updates/tokens. The aggregate arms and final scores matched v0.3. A newly created v0.4 run has a different implementation signature. Copies of existing v0.3 Bayesian and local HF study directories also reopened successfully under their original signatures. [Compatibility check](src/llm_tuning/legacy.py)

## Distribution checks

```bash
python -m build --no-isolation
python -m venv /private/tmp/llmt-qa-v040-wheel-env
/private/tmp/llmt-qa-v040-wheel-env/bin/python -m pip install --no-index --find-links runs/qa-wheelhouse dist/llm_tuning-0.4.0-py3-none-any.whl
python scripts/package_project.py
python -m zipfile -t dist/LLM_Tuning_v0.4.zip
```

The wheelhouse was populated from pinned binary dependencies. From outside the repository, the fresh core-only environment passed `pip check` without Transformers, PEFT or Optuna. Its installed CLI loaded the bundled corpus and executed all eight ScratchAdamW/TPE trials, spending 480 updates and 222,000 targets for best NLL 1.42328472. It reproduced both primary and quick reports exactly using saved generations alone. The source ZIP allowlist omits the virtual environment, caches, raw QA splits and all external-model weights and recovery states. The three original tiny inference checkpoints remain included.

The ZIP contains 289 members including the manifest. Every CRC and all 288 SHA-256 entries passed. Its file set covers source and evidence while excluding the two Finder metadata files. A fresh extraction passed 162 tests and skipped the real-tokenizer test because downloads are omitted. That same test passed in the acquired checkout. The core-only wheel also reproduced the primary report from the extracted evidence.

```bash
python -m zipfile -e dist/LLM_Tuning_v0.4.zip runs/qa-zip-check
LAB_PY="$PWD/.venv/bin/python"
(cd runs/qa-zip-check/llm-tuning && HF_HUB_OFFLINE=1 PYTHONPATH=src "$LAB_PY" -m pytest -q)
```

---

The following log is the original historical validation record for v0.3.0.

# Validation record · 5 December 2026

The baseline and revised runs used macOS 13.4 arm64, CPython 3.12.16, Torch 2.6.0, NumPy 2.5.5 and SciPy 1.18.1. CLI and notebook training used one Torch CPU thread. Optuna 5.1.0, Transformers 4.57.6 and PEFT 0.22.0 were installed. All HF model operations used local files. [Exact installed versions](requirements-tested.txt)

## Environment and baseline

The machine's system Python was 3.9.6. The validation venv used the available CPython 3.12.16 interpreter. The first all-extras install could not resolve Matplotlib. Installing Matplotlib 3.9.4 and the declared extras succeeded. The commands below use `python` from the activated venv. On this platform the following installation reproduces the recorded versions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-tested.txt -e ".[learn,dev,optuna,hf]"
python -m pip check
```

For the baseline, the exact original source was extracted to a separate directory. The original scripts used the validation interpreter and the original package via `PYTHONPATH`. Paths below use the same temporary locations as the measured run.

```bash
LAB_PY="$PWD/.venv/bin/python"
mkdir -p /private/tmp/llmt-baseline
git archive dd5a084a0654e17222185ca8ea146cde4db6ff3d | tar -xf - -C /private/tmp/llmt-baseline
(
  cd /private/tmp/llmt-baseline
  PYTHONPATH=src HF_HUB_OFFLINE=1 "$LAB_PY" -m pytest -q
  PYTHONPATH=/private/tmp/llmt-baseline/src IPYTHONDIR=/private/tmp/llmt-baseline-ipython MPLCONFIGDIR=/private/tmp/llmt-mpl HF_HUB_OFFLINE=1 "$LAB_PY" scripts/execute_notebooks.py --engine inprocess --output-root /private/tmp/llmt-baseline-measured
  PYTHONPATH=src "$LAB_PY" -m llm_tuning study --config configs/cpu-tpe-scratch-adamw.json --output /private/tmp/llmt-baseline-cli
)
```

The baseline test command returned one failure and 87 passes in 24.90 s. The seven baseline notebooks passed in 79.6 s total. The original CLI returned eight completed trials, 480 updates and best validation NLL 1.41650. Per-method archived and reproduced values, the failing tolerance and the semantic overlap matrix are saved. [Baseline evidence](examples/baseline.json)

## Revised tests and corpus

```bash
HF_HUB_OFFLINE=1 python -m pytest -q
python -m ruff check src tests scripts
python -m pip check
python scripts/make_demo_data.py --output /private/tmp/llmt-regenerated-data
cmp /private/tmp/llmt-regenerated-data/language.json src/llm_tuning/resources/language.json
cmp /private/tmp/llmt-regenerated-data/instructions.json src/llm_tuning/resources/instructions.json
```

The suite passed 106 tests with no skips. Two PEFT warnings describe the GPT-2 Conv1D fan-in/fan-out adjustment. Ruff, dependency checks and both byte comparisons passed. Eighteen additional test cases cover split membership, provenance, test isolation, locking and replay, active-only CLI execution, exact EOS scoring, nucleus equality, HF policies, interrupted promotions and token/step reconciliation. The original multi-step AdamW tolerance was retained. [Test output](examples/test-results.txt)

## Notebook execution

```bash
HF_HUB_OFFLINE=1 IPYTHONDIR=/private/tmp/llmt-ipython MPLCONFIGDIR=/private/tmp/llmt-mpl python scripts/execute_notebooks.py --engine inprocess --output-root notebook_output/release
```

The output directory was new. The runner removed prior execution counts, outputs and execution metadata. Every notebook ran in its own process and in-memory IPython kernel. The following counts come from the delivered notebook files.

| Notebook | Code cells | PNGs | Seconds |
| --- | ---: | ---: | ---: |
| 01 · Bayesian optimization | 9 | 6 | 5.16 |
| 02 · Training and search | 9 | 3 | 62.18 |
| 03 · Fine-tuning and LoRA | 10 | 1 | 20.29 |
| 04 · Decoding and performance | 7 | 1 | 6.34 |
| 05 · Optimizers | 19 | 4 | 3.71 |
| 06 · TPE | 20 | 7 | 6.86 |
| 07 · Resource allocation | 11 | 2 | 3.89 |
| **Total** | **85** | **24** | **108.42** |

All code cells have sequential execution counts and no error outputs. Two notebooks emitted an optional Jupyter widget progress-display warning. The source-symbol AST checks passed. The interactive socket-based Jupyter runner and CUDA were outside this validation run. [Execution log](examples/notebook-execution.json)

## Independent reproduction and CLI examples

```bash
HF_HUB_OFFLINE=1 llm-tuning compare --config configs/paired-cpu.json --output runs/paired-reproduction --finalize
python scripts/check_reproduction.py notebook_output/release/02-search/paired runs/paired-reproduction --output examples/reproduction.json

llm-tuning doctor
llm-tuning pretrain --steps 200 --output runs/base
llm-tuning study --config configs/finetune-conditional-tpe.json --output runs/conditional
for method in grid random bayes tpe halving hyperband pbt optuna tpe-scratch-adamw; do
  llm-tuning study --config "configs/cpu-${method}.json" --output "runs/cli-${method}"
done
for mode in full lora; do
  llm-tuning study --config "configs/finetune-${mode}.json" --output "runs/cli-${mode}"
done

HF_HUB_OFFLINE=1 python scripts/make_hf_demo.py --output runs/hf-base
HF_HUB_OFFLINE=1 llm-tuning hf-study --config configs/hf-demo-tpe.json --output runs/hf-tpe --finalize
llm-tuning generate --checkpoint examples/checkpoints/base.pt --prompt "The amber sensor is " --temperature 0
llm-tuning decode-study --checkpoint examples/checkpoints/full.pt --output runs/decoding.json
llm-tuning benchmark --checkpoint examples/checkpoints/full.pt --output runs/throughput.json
python scripts/export_evidence.py --notebook-output notebook_output/release
```

The independent repeat matched all 396 configurations and 462 observations, all validation scores, 4,392 updates, 489,792 target tokens, 562,176 input slots and the final per-seed report. Times were measured independently. All listed tiny configs completed. The 200-update base reached validation NLL 0.47417. The conditional study completed both modes and used 192 updates. The HF fixture completed 32 pretraining updates and 48 LoRA search updates, then reloaded and scored the selected adapter. The shipped-checkpoint decoding sweep returned three settings and the throughput benchmark returned four. The tests also exercised separate HF search-only/finalize invocations and `llm-tuning finalize` for tiny studies. [Reproduction check](examples/reproduction.json) · [CLI summaries](examples/cli-validation.json)

## Installation and delivery

The release wheel was built and installed in a new venv with no system site packages. The checked dependencies were reused from the local wheel cache. The smoke run executed from outside the source checkout.

```bash
python -m build --wheel --no-isolation --outdir dist
python -m venv /private/tmp/llmt-wheel-env
/private/tmp/llmt-wheel-env/bin/python -m pip install --no-index --find-links /private/tmp/llmt-core-wheels dist/llm_tuning-0.3.0-py3-none-any.whl
LAB_ROOT="$PWD"
(
  cd /private/tmp
  /private/tmp/llmt-wheel-env/bin/python -m pip check
  /private/tmp/llmt-wheel-env/bin/llm-tuning study --config "$LAB_ROOT/configs/cpu-tpe-scratch-adamw.json" --output /private/tmp/llmt-wheel-smoke
)
```

Imports came from the new venv's `site-packages`. The wheel loaded the packaged split and all 432 training records. The separate core-only CLI run matched the checkout's selected configuration, NLL 1.42328472, 222,000 target tokens and 480 optimizer updates. The three shipped tiny checkpoints are original models. HF weights, trial directories, environments and caches stay out of the source ZIP. [Wheel installation](examples/wheel-install.json) · [Wheel trial result](examples/wheel-smoke.json)

The final packaging pass also used isolated build environments with the cached build wheels, built a source distribution and then built its wheel. The archive writer checks CRCs and every manifested SHA-256. Extracting the ZIP into a separate directory allows the same content checks independently.

```bash
PIP_NO_INDEX=1 PIP_FIND_LINKS="/private/tmp/llmt-core-wheels /private/tmp/llmt-learn-wheels" python -m build --outdir dist
python scripts/package_project.py
python -m zipfile -t dist/llm-tuning-lab.zip
python -m zipfile -e dist/llm-tuning-lab.zip /private/tmp/llmt-release-extracted
(cd /private/tmp/llmt-release-extracted/llm-tuning && shasum -a 256 -c CHECKSUMS.sha256)
```

The ZIP contained 195 files including the checksum manifest. All 194 content hashes and every ZIP CRC passed. Its member set equaled the project source and evidence file set. The only model binaries were the three selected original tiny checkpoints. A second test invocation from the extracted archive also passed all 106 tests.

```bash
LAB_PY="$PWD/.venv/bin/python"
(cd /private/tmp/llmt-release-extracted/llm-tuning && HF_HUB_OFFLINE=1 PYTHONPATH=src "$LAB_PY" -m pytest -q)
```

GPU execution, downloaded pretrained checkpoints, natural-language benchmark quality and distributed training were not evaluated. The experiment uses fixed, public synthetic splits.
