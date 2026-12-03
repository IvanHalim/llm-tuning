from dataclasses import replace

import pytest
import torch

from llm_tuning.training import Trainer, TrainConfig, learning_rate_at, load_model


def assert_models_equal(a,b,atol=0):
    for name,param in a.state_dict().items():
        torch.testing.assert_close(param,b.state_dict()[name],rtol=0,atol=atol)


def test_exact_resume_preserves_optimizer_sampler_and_dropout(corpus,model_config,tmp_path):
    model_config=replace(model_config,dropout=.25)
    cfg=TrainConfig(max_steps=8,batch_size=3,seed=9)
    full=Trainer(corpus,model_config,cfg)
    full.train_to(8)
    part=Trainer(corpus,model_config,cfg)
    path=tmp_path/'checkpoint.pt'
    part.train_to(3,checkpoint=path)
    resumed=Trainer(corpus,model_config,cfg)
    resumed.restore(path)
    resumed.train_to(8)
    assert_models_equal(full.model,resumed.model)
    assert full.history==resumed.history
    assert full.target_tokens==resumed.target_tokens
    assert full.step==resumed.step==8


def test_interleaved_workers_keep_independent_rng(corpus,model_config):
    cfg=TrainConfig(max_steps=4,batch_size=2,seed=8)
    model_config=replace(model_config,dropout=.3)
    a=Trainer(corpus,model_config,cfg)
    a.train_to(4)
    b=Trainer(corpus,model_config,cfg)
    b.train_to(2)
    other=Trainer(corpus,model_config,replace(cfg,seed=88))
    other.train_to(4)
    b.train_to(4)
    assert_models_equal(a.model,b.model)


def test_accumulation_matches_large_batch_with_variable_padding(corpus,model_config):
    cfg=TrainConfig(max_steps=2,batch_size=4,accumulation_steps=1,seed=33)
    large=Trainer(corpus,model_config,cfg)
    micro=Trainer(corpus,model_config,replace(cfg,batch_size=2,accumulation_steps=2))
    large.train_to(2)
    micro.train_to(2)
    assert_models_equal(large.model,micro.model,atol=1e-6)
    assert large.target_tokens==micro.target_tokens


def test_checkpoint_mismatch_rejected(corpus,model_config,tmp_path):
    cfg=TrainConfig(max_steps=3)
    a=Trainer(corpus,model_config,cfg)
    path=tmp_path/'a.pt'
    a.train_to(1,checkpoint=path)
    b=Trainer(corpus,model_config,replace(cfg,learning_rate=.1))
    with pytest.raises(ValueError,match='changed'):
        b.restore(path)


def test_training_learns_and_model_roundtrip(corpus,model_config,tmp_path):
    a=Trainer(corpus,model_config,TrainConfig(max_steps=35,learning_rate=.01))
    initial=a.train_to(0)['validation_nll']
    path=tmp_path/'a.pt'
    final=a.train_to(35,checkpoint=path)['validation_nll']
    assert final<initial-1
    assert_models_equal(a.model,load_model(path))


def test_lora_only_updates_adapters(corpus,model_config,tmp_path):
    cfg=TrainConfig(max_steps=4)
    base=Trainer(corpus,model_config,cfg)
    path=tmp_path/'base.pt'
    base.train_to(4,checkpoint=path)
    worker=Trainer(corpus,model_config,replace(cfg,mode='lora',lora_rank=2),base_checkpoint=path)
    before={n:p.detach().clone() for n,p in worker.model.named_parameters()}
    worker.train_to(4,checkpoint=tmp_path/'lora.pt')
    assert any(not torch.equal(before[n],p) for n,p in worker.model.named_parameters() if p.requires_grad)
    for n,p in worker.model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(before[n],p)
    assert_models_equal(worker.model,load_model(tmp_path/'lora.pt'))


def test_schedule_horizon_does_not_depend_on_rung():
    cfg=TrainConfig(max_steps=10,warmup_fraction=.2,learning_rate=.01)
    assert learning_rate_at(cfg,0)==pytest.approx(.005)
    assert learning_rate_at(cfg,1)==pytest.approx(.01)
    assert learning_rate_at(cfg,9)==pytest.approx(.001)


def test_lora_requires_pretraining(corpus,model_config):
    with pytest.raises(ValueError,match='pretrained'):
        Trainer(corpus,model_config,TrainConfig(mode='lora'))
