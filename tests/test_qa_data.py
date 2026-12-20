"""No network. A tiny byte BPE gives us a controlled merge over a chat boundary."""
import json
from pathlib import Path

import pytest

from llm_tuning.qa_data import PROMPT, Excluded, encode_example, prepare
from llm_tuning.qa_engine import training_batch
from llm_tuning.utils import fingerprint

CFG = dict(split_seed=12, train_size=2, validation_size=2, final_size=2,
           context_limit=512, max_new_tokens=8)


@pytest.fixture
def chat():
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = sorted(pre_tokenizers.ByteLevel.alphabet()) + ["ĊA"]
    raw = Tokenizer(models.BPE({v: i for i, v in enumerate(vocab)}, [("Ċ", "A")]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    raw.decoder = decoders.ByteLevel()
    template = (
        "{% for m in messages %}{{ bos_token + m.role + '\\n' + m.content + eos_token + '\\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ bos_token + 'assistant\\n' }}{% endif %}"
    )
    return PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<start>",
                                   eos_token="<end>", pad_token="<end>", chat_template=template)


def _check_turn(tokenizer, starts):
    context = "Several decades elapsed. " * 20 + "The archivist's name was Sébastien Lou."
    question = "Who maintained the archives?"
    answer = "Sébastien Lou"
    prefix, target = encode_example(tokenizer, context, question, answer)
    message = {"role": "user", "content": PROMPT.format(context=context, question=question)}
    expected = tokenizer.apply_chat_template(
        [message], add_generation_prompt=True, tokenize=False
    )
    assert len(prefix) > 64 and len(target) > 2
    assert tokenizer.decode(prefix) == expected
    assert prefix.count(tokenizer.bos_token_id) == starts
    assert prefix.count(tokenizer.eos_token_id) == starts - 1
    assert target[-1] == tokenizer.eos_token_id == tokenizer.pad_token_id
    assert tokenizer.decode(target) == answer + tokenizer.eos_token
    x, y, mask = training_batch([dict(prefix=prefix, target=target)], tokenizer.pad_token_id)
    assert mask.all() and x[0, :len(prefix)].tolist() == prefix
    assert y[0].tolist() == [-100] * (len(prefix) - 1) + target


def test_multi_token_chat_crosses_legacy_block_boundary(chat):
    _check_turn(chat, starts=2)
    with pytest.raises(Excluded, match="unstable_token_boundary"):
        encode_example(chat, "abc", "What?", "Answer")  # Ċ + A merges at the boundary
    with pytest.raises(Excluded, match="no_target"):
        encode_example(chat, "abc", "What?", " ")
    for args in [("<end>", "Q", "yes"), ("c", "Q<start>", "x"), ("c", "Q", "yes<end>")]:
        with pytest.raises(Excluded, match="embedded_special_token"):
            encode_example(chat, *args)
    chat.chat_template += "{{ eos_token }}"
    with pytest.raises(Excluded, match="unstable_token_boundary"):
        encode_example(chat, "abc", "What?", "yes")


def test_pinned_smollm_chat_when_acquired():
    from llm_tuning.qa_source import tokenizer, verify
    source = Path("runs/qa-source")
    if not (source / "model/tokenizer.json").is_file():
        pytest.skip("Optional local QA acquisition absent")
    pytest.importorskip("transformers")
    verify(source)
    tok = tokenizer(source)
    _check_turn(tok, starts=3)  # implicit system, user, assistant
    with pytest.raises(Excluded, match="unstable_token_boundary"):
        encode_example(tok, "abc", "What?", "  leading spaces")


def _passage(context, prefix, questions=("Where?", "When?")):
    answers = [{"text": "north", "answer_start": 1}, {"text": "the north", "answer_start": 5}]
    return dict(context=context, qas=[
        dict(id=prefix + str(i), question=q, answers=answers)
        for i, q in enumerate(questions)
    ])


def _write(path, articles):
    path.write_text(json.dumps({"version": "1.1", "data": articles}))
    return path


@pytest.fixture
def sources(tmp_path):
    validation, training = sorted(
        ["East", "West"], key=lambda t: fingerprint([CFG["split_seed"], "title", t.lower()])
    )
    training_docs = [
        dict(title=training, paragraphs=[
            _passage("one two three four five", "t", ["Where?", "When?", " WHERE? "]),
        ]),
        dict(title=validation, paragraphs=[
            _passage("Spring summer autumn winter", "v"),
            _passage("one two three four", "n"),  # Jaccard exactly 4/5
            _passage(" ONE two   three FOUR five ", "d", [" where? "]),
        ]),
    ]
    public_docs = [
        dict(title="Separate", paragraphs=[
            _passage("A distinct green valley", "f"),
            _passage("Spring summer autumn winter!", "s"),
        ]),
        dict(title=training.upper(), paragraphs=[_passage("Another article", "x")]),
    ]
    return _write(tmp_path / "train", training_docs), _write(tmp_path / "dev", public_docs)


def test_grouping_all_source_audit_and_reference_isolation(chat, sources):
    train, dev = sources
    splits, audit = prepare(train, dev, chat, CFG)
    for split, prefix in zip(["train", "validation", "final"], "tvf", strict=True):
        rows, info = splits[split], audit[split]
        assert all(r["id"].startswith(prefix) for r in rows)
        assert info["articles"] == info["contexts"] == 1
        assert info["source_questions"] == info["retained"] + sum(info["excluded"].values())
        assert all(r["answers"] == ["north", "the north"] for r in rows)
        assert all(chat.decode(r["target"]) == "north<end>" for r in rows)
        assert info["split_sha256"] == fingerprint(rows)
    assert audit["train"]["excluded"]["duplicate_pair"] == 1
    assert audit["validation"]["overlap_with_earlier_pools"] == dict(
        titles=0, contexts=1, near_contexts=1, question_context_pairs=1
    )
    assert audit["final"]["excluded"]["shared_title"] == 2
    assert audit["final"]["excluded"]["near_context"] == 2
    assert len({rows[0]["title"] for rows in splits.values()}) == 3
    assert len({rows[0]["context_id"] for rows in splits.values()}) == 3
    for source in sources:
        articles = json.loads(source.read_text())["data"]
        for article in articles:
            for passage in article["paragraphs"]:
                passage["qas"].reverse()
        _write(source, articles[::-1])
    assert prepare(train, dev, chat, CFG) == (splits, audit)
    dev.write_text(dev.read_text().replace("north", "south").replace("answer_start", "unused"))
    changed, _ = prepare(train, dev, chat, CFG)
    for split in ("train", "validation"):
        assert changed[split] == splits[split]
    for a, b in zip(splits["final"], changed["final"], strict=True):
        assert a["target"] != b["target"]
        assert (a["id"], a["prefix"]) == (b["id"], b["prefix"])


def test_limits_are_hard_and_exclusions_account_for_every_id(chat, sources):
    train, dev = sources
    questions = [f"q{i}" for i in range(5)]
    ids = sorted(range(5), key=lambda i: fingerprint([CFG["split_seed"], "id", f"x{i}"]))
    passage = _passage("Complete context", "x", questions)
    qas = passage["qas"]
    qas[ids[0]]["question"] *= 400
    qas[ids[1]]["answers"] = [{"text": "x" * 600}]
    qas[ids[2]]["answers"] = [{"text": " "}]
    _write(dev, [dict(title="new", paragraphs=[passage])])
    splits, audit = prepare(train, dev, chat, dict(CFG, final_size=1))
    assert splits["final"][0]["id"] == f"x{ids[3]}"
    assert audit["final"]["excluded"] == dict(input_too_long=1, target_too_long=1,
                                               no_target=1, outside_budget=1)
    with pytest.raises(ValueError, match="needed 3, retained 2"):
        prepare(train, dev, chat, dict(CFG, final_size=3))
    with pytest.raises(ValueError, match="generation budget"):
        prepare(train, dev, chat, dict(CFG, max_new_tokens=512))


@pytest.mark.parametrize("error", ["version", "impossible", "missing_answers", "duplicate_id"])
def test_reject_wrong_source_or_ids(chat, sources, error):
    train, dev = sources
    data = json.loads(dev.read_text())
    row = data["data"][0]["paragraphs"][0]["qas"][0]
    if error == "version":
        data["version"] = "2.0"
    elif error == "impossible":
        row["is_impossible"] = True
    elif error == "missing_answers":
        row["answers"] = []
    else:
        row["id"] = "t0"
    dev.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SQuAD 1.1|question ID"):
        prepare(train, dev, chat, CFG)
