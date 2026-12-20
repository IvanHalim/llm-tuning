# Dataset card · SQuAD 1.1 short answers

The task asks a causal language model to generate a short answer from a question and a complete English Wikipedia passage. The project holds out a subset of **public SQuAD development data** for final assessment. There is no access to the official hidden test.

## Source and attribution

Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev and Percy Liang (2016), [SQuAD](https://aclanthology.org/D16-1264/), with questions from crowdworkers and passages from Wikipedia contributors. The [publisher](https://rajpurkar.github.io/SQuAD-explorer/) also distributes SQuAD 2.0. This study uses only the two v1.1 JSON files below, retrieved and verified on 20 December 2026. The [maintained dataset card](https://huggingface.co/datasets/rajpurkar/squad) provides additional context.

| File | Questions | SHA-256 |
| --- | ---: | --- |
| [Training](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json) | 87,599 | `3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955` |
| [Public development](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json) | 10,570 | `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9` |

SQuAD and the dataset derivatives here, including selected IDs, article titles, reference answers and excerpts in saved results and lessons, are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include grouping, filtering, tokenization, selecting records and adding model predictions and measurements. The repository's [MIT license](../LICENSE) applies to its code. The raw dataset files and locally prepared passages stay outside the release archive.

## Reconstruct the split

1. [Verify the source hashes](../src/llm_tuning/qa_source.py). [Preparation](../src/llm_tuning/qa_data.py) checks version `1.1`, requires answerable questions and rejects repeated or missing IDs.
2. Normalize text for matching only with Unicode NFKC, whitespace folding and case folding. For titles first URL-decode and replace underscores with spaces. Rank distinct training titles by the SHA-256 [fingerprint](../src/llm_tuning/utils.py) of `[1804, "title", normalized_title]`. The first fifth rounded down (88 of 442) goes to validation. Keep the other 354 titles for training. The 48 official public development titles supply the final pool. Rank questions within each pool by the fingerprint of `[1804, "id", question_id]`.
3. Audit the complete source pools in training, validation, final order. Exclude rows from later pools with a shared title, identical normalized context or near-identical context in an earlier pool, even if that earlier row falls outside its size cap. Near means a Jaccard similarity of at least 0.80 between the sets of distinct Unicode words (`\w+`) in the normalized contexts. This test can flag reordered text and miss paraphrases. Count normalized question/context overlaps separately. Within a pool keep the first ranked occurrence of a duplicate pair.
4. Scan remaining IDs in rank order until the configured size is reached. Preserve the full passage. Keep the inference prefix only if it leaves room for the entire generation budget. Require the first reference through end of turn to fit with the same prefix. Never crop around a gold span or read the supplied offsets. A longer reference can fit the context and still exceed the generation budget. Its question remains eligible and a truncated prediction is scored as generated.
5. Freeze the ordered IDs, full-record hashes, audit, tokenization policy and evaluation settings in the [study manifest](../src/llm_tuning/qa_protocol.py). Local records retain original title, question ID, context, question and all answer strings in publisher order. The context identifier fingerprints the original passage string. Each record also stores the exact token arrays for the prefix and target.

## Primary preparation audit

These counts use the [primary protocol](qa_protocol.md) with a 320-token context limit and 16 tokens reserved for generation. Every source question has one disposition. Outside budget counts remaining questions after the cap, before testing their token lengths.

| Disposition | Training | Validation | Final |
| --- | ---: | ---: | ---: |
| Source questions | 70,204 | 17,395 | 10,570 |
| Near-context exclusion | 0 | 19 | 14 |
| Within-pool duplicate pair | 149 | 44 | 39 |
| Prefix too long | 14 | 5 | 22 |
| Outside budget | 69,913 | 17,287 | 10,431 |
| **Retained questions** | **128** | **40** | **64** |
| Distinct retained passages | 128 | 40 | 62 |
| Distinct retained articles | 109 | 33 | 30 |

There were no cross-pool title, exact normalized context or normalized question/context matches. Four near contexts in validation and three in public development accounted for all 33 near-context exclusions. No scanned example had an empty target, invalid boundary or overlong first reference after the prefix check. The budget favors shorter inputs. Article and passage clustering reduces the independent information available in a small sample. Downstream separation cannot rule out pretraining exposure to Wikipedia, SQuAD or related prompts.

## Which tokens count?

`squad11/chat-prefix-through-eot-v1` uses the [pinned native template](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer_config.json). Calling [apply_chat_template](https://huggingface.co/docs/transformers/chat_templating) with the user turn and a generation prompt produces the default system turn, the complete user turn and the assistant header. A second call serializes the whole conversation with the first accepted answer. Its leading token IDs must equal the inference prefix exactly. A subword merge across this boundary causes rejection.

The target is the remaining answer through the single end-of-turn token. Only trailing formatting whitespace may follow it. Decoding the answer must recover its original text. The audit counts empty inputs or targets, embedded special tokens, boundary changes and round-trip failures. [Training](../src/llm_tuning/qa_engine.py) shifts once, predicting the first answer token from the last prefix position. End of turn and padding both have ID 2. Masks depend on position, so a real end of turn contributes to the loss. [Boundary tests](../tests/test_qa_data.py) include a forced subword merge and run on the real tokenizer when acquired. See [scoring](qa_scoring.md) for the separate use of all references in EM and F1.
