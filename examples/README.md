# Measured examples

These files were produced by the included notebooks on a CPU. They are measured snapshots, not expected-output fixtures that the code silently substitutes for training.

| Folder | Evidence |
| --- | --- |
| `01-bayes/` | Synthetic objective observations and optimization plot |
| `02-search/` | Eight real-training policy runs, CSV/HTML/JSON reports, validation selection and seed confirmation |
| `03-finetuning/` | Full versus LoRA reports against a common 120-update base |
| `04-inference/` | Decoding scores and actual timing measurements |
| `05-optimizers/` | NumPy/tensor AdamW numerical checks, actual transformer parity, optimizer trajectories |
| `06-tpe/` | Conditional branch observations, eight-seed synthetic comparison, six real TPE + ScratchAdamW training trials |
| `07-allocation/` | Hyperband budget trace and actual PBT reports/lineage |
| `checkpoints/` | Three original, small trained models from notebook 03 |
| `notebook-execution.json` | Successful execution of all 77 code cells across seven notebooks |
| `test-results.txt` | Full automated suite: 88 passing tests, one expected PEFT warning |
| `wheel-smoke.json` | Eight-trial CPU teaching-TPE + ScratchAdamW study run from an installed wheel in a separate environment |

The measured report snapshots omit intermediate trial/optimizer checkpoints. Their `checkpoint` fields refer to the original run structure; rerun the corresponding notebook to reproduce that full directory. Only the three selected models in `checkpoints/` are shipped. The experiment manifests preserve the original configuration/provenance, including historical local base-file paths; do not use those snapshot folders as resumable study directories on another machine.

`checkpoints/base.pt` is the tiny language model after 120 updates. `full.pt` and `lora.pt` are validation-selected 60-update adaptations to the synthetic instruction task. All tensors required for inference are included, even for LoRA; no external base model is needed to use these tiny-model checkpoints. `provenance.json` records their exact configurations and validation metrics. These are original toy models, not redistributed third-party pretrained weights.

From the project root:

```python
from llm_tuning.training import load_model
from llm_tuning.inference import DecodingConfig, generate
from llm_tuning.data import ByteTokenizer

model = load_model("examples/checkpoints/full.pt")
prompt = "Unit amber, sensor, status hot.\nAction:"
tokens = generate(model, prompt, DecodingConfig(temperature=0, max_new_tokens=24))[0]
print(ByteTokenizer().decode(tokens))
```

The snapshots demonstrate the machinery. Short synthetic runs do not establish which method is generally best. Changing CPU load changes timings; changing versions, seeds, data, or hardware can change numerical results. The examples' synthetic grammar is shared across splits.
