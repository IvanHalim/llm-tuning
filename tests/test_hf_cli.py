import json

import pytest

from llm_tuning.cli import main


@pytest.fixture
def local_hf_model(tmp_path):
    pytest.importorskip('transformers')
    pytest.importorskip('peft')
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    path=tmp_path/'local-model'
    vocab={'[PAD]':0,'[UNK]':1,'[BOS]':2,'[EOS]':3,'red':4,'blue':5,'green':6,'Q':7,'A':8}
    raw=Tokenizer(WordLevel(vocab,unk_token='[UNK]'))
    raw.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',pad_token='[PAD]',
                                      bos_token='[BOS]',eos_token='[EOS]')
    tokenizer.save_pretrained(path)
    model=GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_positions=32,n_embd=16,n_layer=1,n_head=2,
                                    bos_token_id=2,eos_token_id=3,pad_token_id=0))
    model.save_pretrained(path)
    return path


@pytest.mark.parametrize('mode',['full','lora'])
def test_hf_local_train_select_reload_and_test(local_hf_model,corpus,tmp_path,mode):
    from llm_tuning.hf import HFConfig, run_hf
    data=tmp_path/'corpus.json'
    data.write_text(json.dumps({'splits':corpus.splits}))
    cfg=HFConfig(model_path=str(local_hf_model),corpus_path=str(data),mode=mode,
                 trials=2,steps=2,block_size=16,batch_size=2,ranks=(2,))
    result=run_hf(cfg,tmp_path/'study')
    assert not (tmp_path/'study'/'final-test.json').exists()
    assert result['best']['validation_nll']>0
    final=run_hf(cfg,tmp_path/'study',finalize=True)
    assert final['final_test']['target_tokens']>0
    assert final['best']==result['best']


def test_hf_response_mask_and_padding(local_hf_model):
    from transformers import AutoTokenizer
    from llm_tuning.hf import hf_blocks
    tok=AutoTokenizer.from_pretrained(local_hf_model,local_files_only=True)
    x,y,mask=hf_blocks([{'prompt':'Q red','response':'A blue'}],tok,8)
    assert y[y!=-100].tolist()==[8,5,3]
    assert mask.sum()==5
    assert x.shape==y.shape==mask.shape==(1,8)


def test_cli_doctor(capsys):
    main(['doctor'])
    result=json.loads(capsys.readouterr().out)
    assert 'torch' in result['packages']


def test_cli_pretrain_resume_and_generate(tmp_path,capsys):
    from llm_tuning.utils import file_sha256
    folder=tmp_path/'base'
    main(['pretrain','--steps','2','--output',str(folder)])
    capsys.readouterr()
    before=file_sha256(folder/'checkpoint.pt')
    main(['pretrain','--steps','2','--output',str(folder)])
    capsys.readouterr()
    assert file_sha256(folder/'checkpoint.pt')==before
    main(['generate','--checkpoint',str(folder/'checkpoint.pt'),'--max-new-tokens','2'])
    assert 'continuation' in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("method", ["grid", "tpe", "optuna", "successive-halving", "hyperband"])
def test_hf_shared_policies_only_select_finalists(local_hf_model, corpus, tmp_path, method, monkeypatch):
    from llm_tuning import hf
    if method == "optuna":
        pytest.importorskip("optuna")
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"splits": corpus.splits}))
    original = hf.hf_blocks
    def training_only(records, *args):
        assert records != corpus.splits["test"]
        return original(records, *args)
    monkeypatch.setattr(hf, "hf_blocks", training_only)
    cfg = hf.HFConfig(model_path=str(local_hf_model), corpus_path=str(data), mode="full", method=method,
                      trials=5, steps=2, min_steps=1, block_size=16, eta=2)
    result = hf.run_hf(cfg, tmp_path / "run")
    assert result["best"]["budget"] == 2
    assert result["optimizer_updates"] == sum(e["added_steps"] for e in result["events"])
    assert result["input_slots"] == result["optimizer_updates"] * cfg.batch_size * cfg.block_size
    assert not (tmp_path / "run/final-test.json").exists()


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_hf_interrupted_promotion_matches_uninterrupted_budget(local_hf_model, corpus, tmp_path, mode, monkeypatch):
    from dataclasses import replace
    from llm_tuning import hf
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"splits": corpus.splits}))
    cfg = hf.HFConfig(model_path=str(local_hf_model), corpus_path=str(data), mode=mode,
                      method="successive-halving", steps=4, min_steps=2, eta=2, trials=1, block_size=16, ranks=(2,))
    reference = hf.run_hf(replace(cfg, method="random"), tmp_path / "reference")["best"]
    original = hf._train_rung
    completed = []
    def interrupt(*args, **kwargs):
        budget = args[4]
        if budget == 4:
            raise KeyboardInterrupt()
        completed.append(budget)
        return original(*args, **kwargs)
    out = tmp_path / "promoted"
    monkeypatch.setattr(hf, "_train_rung", interrupt)
    with pytest.raises(KeyboardInterrupt):
        hf.run_hf(cfg, out)
    assert completed == [2]
    assert json.loads((out / "trials/sh-0000/failure.json").read_text())["status"] == "interrupted"
    monkeypatch.setattr(hf, "_train_rung", original)
    promoted = hf.run_hf(cfg, out)
    best = promoted["best"]
    assert promoted["optimizer_updates"] == 4 and best["added_steps"] == 2
    assert best["params"] == reference["params"]
    assert best["target_tokens"] == reference["target_tokens"]
    assert best["validation_nll"] == reference["validation_nll"]
    assert not (out / "trials/sh-0000/failure.json").exists()
