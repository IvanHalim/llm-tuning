# Data formats and provenance

The [SQuAD 1.1 card](qa_data.md) defines the separate v0.4 reading-comprehension schema. It preserves full passages, grouping keys, IDs and multiple answers. The formats below remain available to the tiny and local HF exercises.

## Bundled device observations

One semantic key identifies a device observation: the tuple of name, device and status. The generator enumerates all 24 × 6 × 4 keys, shuffles them once with Python seed 1804, and assigns 432/72/72 to train/validation/test. It then renders each key as a service report and as an instruction prompt with its action. All original combinations and all original instruction splits, labels and ordering are preserved. The partition identifier is `device-action/group-split-v2`.

| Evaluation | Training exposure | Measured quantity |
| --- | --- | --- |
| Language modeling | Shared template, vocabulary and rule, unseen report and triple | Mean next-byte NLL across every nonpadding target, including EOS |
| Instruction adaptation | Familiar task rule and components, unseen triple throughout both training stages | Teacher-forced response-byte NLL for selection. For task success, exact greedy response bytes with EOS inside 32 new tokens, once per held-out prompt |
| Decoder sweep | Development prompts from the instruction corpus | Normalized text matches and diversity for a prefix of validation prompts under stated sampling seeds |
| Custom or third-party base | Depends on user-supplied data and base-model history | Held-out examples relative to the declared splits. Semantic novelty requires separate provenance |

The val/test triples also occupy different groups from each other. Reusing names, device types and the same four correct actions is intentional transfer. Producing an action for an unseen combination requires applying a familiar rule. These outputs cannot establish generalization to a new rule or natural instructions.

Regenerate both JSON resources with `python scripts/make_demo_data.py` after installation. The loader verifies every declared fixture record, including the answer, against its assigned partition. Tiny checkpoints trained under this protocol carry the identifier. Adapting from an older or unverified base to the bundled strict corpus raises an error. The generator and the independent cross-stage tests are in the project. [Generator](../src/llm_tuning/fixtures.py) · [Protocol tests](../tests/test_protocol.py)

Corpus loading reads all three splits for schema, partition integrity and content fingerprints. Search constructs training and validation tensors only. Explicit finalization is the first step that scores test targets.

Your JSON file must have these three explicit nonempty splits:

```json
{
  "description": "My corpus, source and license recorded here",
  "splits": {
    "train": [{"text": "A training document."}],
    "validation": [{"text": "A different development document."}],
    "test": [{"text": "A held-out final document."}]
  }
}
```

For response-only supervised fine-tuning, use records with exactly `prompt` and `response`:

```json
{"prompt": "Unit amber, sensor, status hot.\nAction:", "response": " inspect fan."}
```

Keep any required spaces/newlines in the fields. The byte model concatenates prompt and response bytes without inserting a hidden separator. The HF adapter tokenizes those fields separately, so use explicit boundary markers compatible with your model; it does not automatically apply a chat template. Real chat-model data should contain the model's intended serialized prompt format.

The loader rejects duplicate normalized full-text documents or prompts, including across splits. Normalization uses Unicode NFKC, whitespace folding, and case folding for duplicate detection only; training retains the original text. It does not detect paraphrases, shared authors, duplicated response passages, near-duplicate documents, or group leakage. Before creating the JSON, group by document/source/user/time as appropriate and keep correlated records in the same split. Exclude test material from base-model training and pretraining corpora too; the tool cannot infer external pretraining provenance.

Never randomly split overlapping token windows. Split whole source documents first, then tokenize. The tokenizer and chunker never join documents or splits. Custom labels and metadata are not silently ignored: remove them or explicitly map them into this schema in your own preprocessing step.

For a new task, record acquisition date, license, filtering, deduplication, split rationale, and evaluation metric in your own dataset card. Set `corpus_path` to the JSON path in a copied config; no online dataset connector is required.
