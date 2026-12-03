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
