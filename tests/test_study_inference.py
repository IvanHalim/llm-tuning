from dataclasses import asdict, replace
import json

import pytest
import torch

from llm_tuning.inference import DecodingConfig, benchmark, filtered_logits, generate, pareto_front
from llm_tuning.model import TinyDecoder
from llm_tuning.study import Study, StudyConfig
from llm_tuning.training import Trainer


def small_study(corpus,model_config,tmp_path,method='bayes'):
    path=tmp_path/'corpus.json'
    path.write_text(json.dumps({'splits':corpus.splits}))
    return StudyConfig(method=method,trials=4,max_steps=4,min_steps=2,eta=2,
                       model=asdict(model_config),training={'batch_size':2},corpus_path=str(path))


@pytest.mark.parametrize('method',['grid','random','bayes','successive-halving','hyperband','pbt','optuna'])
def test_complete_studies_select_full_budget_and_export(corpus,model_config,tmp_path,method):
    if method=='optuna':
        pytest.importorskip('optuna')
    cfg=small_study(corpus,model_config,tmp_path,method)
    out=tmp_path/'run'
    result=Study(cfg,out).run()
    assert result['best']['budget']==4
    assert result['optimizer_updates']>=4
    assert (out/result['checkpoint']).exists()
    assert (out/'report.html').exists()
    assert (out/'trials.csv').exists()
    assert not (out/'final-test.json').exists()
    assert Study(cfg,out).run()==result


def test_resume_cached_events_without_training(corpus,model_config,tmp_path,monkeypatch):
    cfg=small_study(corpus,model_config,tmp_path,'successive-halving')
    out=tmp_path/'run'
    first=Study(cfg,out).run()
    (out/'summary.json').unlink()
    def no_train(*a,**kw):
        raise AssertionError('Completed rung was retrained')
    monkeypatch.setattr(Trainer,'train_to',no_train)
    assert Study(cfg,out).run()==first


def test_pbt_partial_round_resume_matches_uninterrupted(corpus,model_config,tmp_path,monkeypatch):
    cfg=small_study(corpus,model_config,tmp_path,'pbt')
    expected=Study(cfg,tmp_path/'reference').run()
    original=Trainer.train_to
    calls=0
    def interrupted(self,*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==6:
            raise RuntimeError('simulated interruption')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Trainer,'train_to',interrupted)
    with pytest.raises(RuntimeError,match='simulated'):
        Study(cfg,tmp_path/'resume').run()
    monkeypatch.setattr(Trainer,'train_to',original)
    actual=Study(cfg,tmp_path/'resume').run()
    assert actual['best']['validation_nll']==expected['best']['validation_nll']
    assert actual['best']['params']==expected['best']['params']
    assert actual['optimizer_updates']==expected['optimizer_updates']==16


def test_final_confirmation_is_explicit_and_idempotent(corpus,model_config,tmp_path):
    cfg=small_study(corpus,model_config,tmp_path)
    study=Study(cfg,tmp_path/'run')
    study.run()
    result=study.finalize([5,6])
    assert len(result['runs'])==2
    assert result['sample_sd_test_nll'] is not None
    assert study.finalize([5,6])==result
    with pytest.raises(ValueError,match='different seeds'):
        study.finalize([7])


def test_study_configuration_change_rejected(corpus,model_config,tmp_path):
    cfg=small_study(corpus,model_config,tmp_path)
    Study(cfg,tmp_path/'run')
    with pytest.raises(ValueError,match='different study'):
        Study(replace(cfg,seed=91),tmp_path/'run')


def test_top_p_keeps_threshold_crossing_token():
    logits=torch.tensor([[.5,.3,.2]]).log()
    filtered=filtered_logits(logits,DecodingConfig(temperature=1,top_k=0,top_p=.6))
    assert torch.isfinite(filtered).tolist()==[[True,True,False]]


def test_top_k_retains_largest():
    result=filtered_logits(torch.tensor([[1.,3.,2.,4.]]),DecodingConfig(top_k=2,top_p=1))
    assert torch.isfinite(result).tolist()==[[False,True,False,True]]


def test_generation_greedy_deterministic_and_crop(model_config):
    model=TinyDecoder(model_config)
    cfg=DecodingConfig(temperature=0,max_new_tokens=5)
    a=generate(model,'x'*40,cfg,seed=1,stop_at_eos=False)
    b=generate(model,'x'*40,cfg,seed=9,stop_at_eos=False)
    assert a==b and len(a[0])==5
    assert model.training


def test_generation_sampling_reproducible(model_config):
    model=TinyDecoder(model_config)
    cfg=DecodingConfig(max_new_tokens=8)
    assert generate(model,'hi',cfg,seed=9)==generate(model,'hi',cfg,seed=9)


def test_benchmark_counts_generated_tokens(model_config):
    rows=benchmark(TinyDecoder(model_config),batch_sizes=(2,),lengths=(3,),repeats=2,warmup=0)
    assert rows[0]['tokens_per_second']*rows[0]['median_seconds']==pytest.approx(6)
    assert rows[0]['cuda_peak_allocated_bytes'] is None


def test_pareto_minimizes_both():
    rows=[{'loss':1,'cost':3},{'loss':2,'cost':2},{'loss':3,'cost':4}]
    assert pareto_front(rows,loss_key='loss',cost_key='cost')==rows[:2]
