"""Local, question-level SQuAD 1.1 preparation for the chat adaptation study."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from urllib.parse import unquote

from .data import _canonical
from .utils import fingerprint

PROMPT = (
    "Passage:\n{context}\n\nQuestion: {question}\n"
    "Answer with a short phrase copied from the passage. Give only the answer."
)
MASK_VERSION = "squad11/chat-prefix-through-eot-v1"


class Excluded(ValueError):
    """An individual example that cannot be supervised under the fixed protocol."""


def encode_example(tokenizer, context: str, question: str, answer: str) -> tuple[list, list]:
    """Verify the inference prefix against the *jointly* tokenized assistant turn.

    The prefix is input-only. The target includes the native end of turn but
    excludes any subsequent formatting newline. The trainer handles the shift.
    """
    eos = tokenizer.eos_token_id
    if eos is None or not tokenizer.chat_template:
        raise ValueError("The QA protocol requires a chat template and EOS")
    if not context.strip() or not question.strip():
        raise Excluded("empty_input")
    if not answer.strip():
        raise Excluded("no_target")
    user = PROMPT.format(context=context, question=question)
    if any(token in user or token in answer for token in tokenizer.all_special_tokens):
        raise Excluded("embedded_special_token")
    messages = [{"role": "user", "content": user}]
    prefix = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True
    )["input_ids"]
    complete = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": answer}],
        add_generation_prompt=False, tokenize=True, return_dict=True,
    )["input_ids"]
    if not prefix or complete[:len(prefix)] != prefix:
        raise Excluded("unstable_token_boundary")
    tail = complete[len(prefix):]
    if tail.count(eos) != 1:
        raise ValueError("Expected one assistant end-of-turn token")
    end = tail.index(eos)
    if not end:
        raise Excluded("no_target")
    if tokenizer.decode(tail[end + 1:]).strip():
        raise ValueError("Unexpected content after the assistant turn")
    if tokenizer.decode(tail[:end], clean_up_tokenization_spaces=False) != answer:
        raise Excluded("answer_roundtrip")
    return prefix, tail[:end + 1]


def _read(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != "1.1":
        raise ValueError("Expected publisher SQuAD 1.1 JSON")
    for article in payload["data"]:
        for passage in article["paragraphs"]:
            context = passage["context"]
            context_id = fingerprint(context)
            for qa in passage["qas"]:
                if "is_impossible" in qa or not qa["answers"]:
                    raise ValueError("Expected answerable SQuAD 1.1 questions only")
                yield dict(id=qa["id"], title=article["title"], context=context,
                           context_id=context_id, question=qa["question"],
                           answers=[a["text"] for a in qa["answers"]])


def _title(row):
    return _canonical(unquote(row["title"]).replace("_", " "))


def _partition(train_path, dev_path, seed):
    training = list(_read(train_path))
    titles = sorted({_title(q) for q in training}, key=lambda t: fingerprint([seed, "title", t]))
    if len(titles) < 2:
        raise ValueError("Need two or more training titles")
    held = set(titles[:max(1, len(titles) // 5)])
    pools = {"train": [], "validation": [], "final": list(_read(dev_path))}
    for row in training:
        pools["validation" if _title(row) in held else "train"].append(row)
    ids = set()
    for pool in pools.values():
        for row in pool:
            if not row["id"] or row["id"] in ids:
                raise ValueError("Missing or duplicate question ID")
            ids.add(row["id"])
        pool.sort(key=lambda r: fingerprint([seed, "id", r["id"]]))
    return pools


def _audit(pools):
    """Audit *source* pools before tokenization or size caps. Earlier pools win."""
    raw = {r["context"] for rows in pools.values() for r in rows}
    norm = {c: _canonical(c) for c in raw}
    vocabulary = {}
    word_sets = {}
    for c in sorted(set(norm.values())):
        unique = set(re.findall(r"\w+", c)) or {c}
        word_sets[c] = frozenset(vocabulary.setdefault(w, len(vocabulary)) for w in sorted(unique))
    frequencies = Counter(w for words in word_sets.values() for w in words)
    index = defaultdict(list)
    prior_titles, prior_contexts, prior_pairs = set(), set(), set()
    for split, pool in pools.items():
        titles = {_title(row) for row in pool}
        contexts = {norm[row["context"]] for row in pool}
        duplicates = contexts & prior_contexts
        near = set()
        # Jaccard >= 4/5 requires >= ceil(4n/5) shared words in a set
        # of size n. Its first common word must occur in the first floor(n/5)+1
        # words of BOTH ordered sets. Rare words first keeps postings short.
        pending = {}
        for context in contexts - duplicates:
            words = word_sets[context]
            prefix = sorted(words, key=lambda w: (frequencies[w], w))[:len(words) // 5 + 1]
            pending[context] = prefix
            for other in {c for word in prefix for c in index.get(word, ())}:
                previous = word_sets[other]
                smaller, larger = sorted((len(words), len(previous)))
                if 5 * smaller < 4 * larger:
                    continue
                # |A or B| = |A| + |B| - |A and B|, so one intersection suffices.
                if 9 * len(words & previous) >= 4 * (larger + smaller):
                    near.add(context)
                    break
        counts, pairs, eligible = Counter(), set(), []
        for row in pool:
            context = norm[row["context"]]
            pair = (context, _canonical(row["question"]))
            if _title(row) in prior_titles:
                counts["shared_title"] += 1
            elif context in duplicates:
                counts["shared_context"] += 1
            elif context in near:
                counts["near_context"] += 1
            elif pair in pairs:
                counts["duplicate_pair"] += 1
            else:
                eligible.append(row)
            pairs.add(pair)
        overlap = dict(titles=len(titles & prior_titles), contexts=len(duplicates),
                       near_contexts=len(near), question_context_pairs=len(pairs & prior_pairs))
        info = dict(source_questions=len(pool), source_titles=len(titles),
                    source_contexts=len(contexts), overlap_with_earlier_pools=overlap)
        yield split, eligible, counts, info
        prior_titles.update(titles)
        prior_contexts.update(contexts)
        prior_pairs.update(pairs)
        for context, prefix in pending.items():
            for word in prefix:
                index[word].append(context)


def prepare(train_path, dev_path, tokenizer, config):
    """Return JSON-ready full records and a compact audit with no passage text."""
    limit, reserve = config["context_limit"], config["max_new_tokens"]
    if not 0 < reserve < limit:
        raise ValueError("Reserve a positive generation budget below context_limit")
    seed = config["split_seed"]
    pools = _partition(train_path, dev_path, seed)
    splits, audit = {}, {}
    for split, pool, counts, info in _audit(pools):
        size = config[f"{split}_size"]
        if size < 1:
            raise ValueError("Split sizes must be positive")
        rows = []
        counts["no_target"] = 0
        for i, row in enumerate(pool):
            if len(rows) == size:
                counts["outside_budget"] = len(pool) - i
                break
            try:
                prefix, target = encode_example(
                    tokenizer, row["context"], row["question"], row["answers"][0]
                )
            except Excluded as error:
                counts[str(error)] += 1
                continue
            if len(prefix) + reserve > limit:
                counts["input_too_long"] += 1
            elif len(prefix) + len(target) > limit:
                counts["target_too_long"] += 1
            else:
                rows.append(dict(row, prefix=prefix, target=target))
        if len(rows) != size:
            raise ValueError(f"{split}: needed {size}, retained {len(rows)}, excluded {dict(counts)}")
        splits[split] = rows
        audit[split] = dict(
            **info, excluded=dict(counts), retained=len(rows),
            articles=len({_title(row) for row in rows}),
            contexts=len({row["context_id"] for row in rows}),
            ids_sha256=fingerprint([row["id"] for row in rows]),
            split_sha256=fingerprint(rows),
        )
    return splits, audit
