from dataclasses import asdict
import json

import numpy as np
import pytest
from scipy.integrate import quad

from llm_tuning.space import Dimension, SearchSpace
from llm_tuning.study import Study, StudyConfig
from llm_tuning.tpe import (Parzen1D, CategoricalParzen, ProductDensity,
                            IndependentTPE, ConditionalTPE, split_trials)


@pytest.mark.parametrize("observations", [[], [0], [1], [.2,.2,.2], [0,.01,.5,.9,1]])
def test_parzen_density_integrates_to_one(observations):
    density = Parzen1D(observations)
    integral,_ = quad(lambda x: float(np.exp(density.log_pdf(x))),0,1,epsabs=1e-10)
    assert integral == pytest.approx(1,abs=2e-9)
    assert np.isneginf(density.log_pdf([-1,2])).all()
    assert np.isfinite(density.log_pdf([0,1])).all()


def test_parzen_sampling_matches_its_density():
    density = Parzen1D([.1,.12,.16,.8],min_bandwidth=.02)
    samples = density.sample(np.random.default_rng(99),60000)
    assert ((samples>=0)&(samples<=1)).all()
    for edge in [.2,.5,.85]:
        integral,_ = quad(lambda x: float(np.exp(density.log_pdf(x))),0,edge)
        assert np.mean(samples<=edge) == pytest.approx(integral,abs=.008)


def test_categorical_smoothing_has_prior_mass():
    d = CategoricalParzen(["a","b"],["a","a"],prior_weight=1)
    np.testing.assert_allclose(d.probabilities,[2.5/3,.5/3])
    assert np.isfinite(d.log_prob("b"))


def test_rank_split_minimizes_and_is_stable_with_ties():
    rows=[{"id":i} for i in range(4)]
    good,bad=split_trials(rows,[4,1,1,2],fraction=.5)
    assert good==[rows[1],rows[2]]
    assert bad==[rows[3],rows[0]]


def test_log_transform_ratio_and_integer_values():
    space=SearchSpace({"lr":Dimension("float",1e-5,1e-1,log=True),
                       "count":Dimension("int",1,3)})
    a=ProductDensity(space,[{"lr":1e-3,"count":2}])
    b=ProductDensity(space,[{"lr":1e-2,"count":1}])
    point={"lr":1e-3,"count":2}
    jacobian=1/(point['lr']*np.log(1e-1/1e-5))
    raw_ratio=(np.exp(a.log_prob(point))*jacobian)/(np.exp(b.log_prob(point))*jacobian)
    assert np.log(raw_ratio)==pytest.approx(a.log_prob(point)-b.log_prob(point))
    rng=np.random.default_rng(33)
    for _ in range(100):
        row=a.sample(rng)
        assert 1e-5<=row['lr']<=1e-1 and isinstance(row['count'],int)


def test_candidate_selection_maximizes_the_actual_density_ratio():
    space=SearchSpace({"x":Dimension("float",0,1)})
    rows=[{"x":v} for v in [.1,.3,.6,.9]]
    scores=[3,2,0,4]
    sampler=IndependentTPE(space)
    chosen=sampler.suggest(rows,scores,np.random.default_rng(5))
    good,bad=sampler.fit(rows,scores)
    ratios=[good.log_prob(p)-bad.log_prob(p) for p in sampler.last_candidates]
    np.testing.assert_allclose(ratios,sampler.last_log_ratios)
    assert chosen==sampler.last_candidates[int(np.argmax(ratios))]
    assert chosen==IndependentTPE(space).suggest(rows,scores,np.random.default_rng(5))


def test_conditional_tree_never_fills_inactive_parameters():
    branches={"sgd":SearchSpace({"momentum":Dimension("float",0,.99)}),
              "adam":SearchSpace({"beta2":Dimension("float",.8,.999)})}
    sampler=ConditionalTPE(branches)
    rows=[{"optimizer":"sgd","momentum":.9},{"optimizer":"sgd","momentum":.5},
          {"optimizer":"sgd","momentum":.2},{"optimizer":"adam","beta2":.95}]
    scores=[1,2,3,4]
    good,bad=sampler.fit(rows,scores)
    # No good Adam observations: its child remains the normalized prior, not zero mass.
    assert float(good.children['adam'].estimators['beta2'].log_pdf(.5))==0
    for seed in range(10):
        p=sampler.suggest(rows,scores,np.random.default_rng(seed))
        assert set(p)==({'optimizer','momentum'} if p['optimizer']=='sgd' else {'optimizer','beta2'})
        assert np.isfinite(good.log_prob(p)-bad.log_prob(p))
    with pytest.raises(ValueError):
        sampler.suggest(rows+[{'optimizer':'sgd','momentum':.9,'beta2':.95}],scores+[0],np.random.default_rng(0))


@pytest.mark.parametrize("scores", [[1,float('nan')],[1,float('inf')],[1]])
def test_nonfinite_or_mismatched_history_rejected(scores):
    space=SearchSpace({'x':Dimension('float',0,1)})
    with pytest.raises(ValueError):
        IndependentTPE(space).suggest([{'x':.2},{'x':.3}],scores,np.random.default_rng(0))


def test_unsupported_log_integer_domain_is_explicit():
    with pytest.raises(ValueError,match='log-int'):
        IndependentTPE(SearchSpace({'x':Dimension('int',1,8,log=True)}))


def test_tpe_and_scratch_adamw_end_to_end_replay(corpus,model_config,tmp_path,monkeypatch):
    path=tmp_path/'corpus.json'
    path.write_text(json.dumps({'splits':corpus.splits}))
    config=StudyConfig(method='tpe',trials=5,max_steps=3,min_steps=1,
                       model=asdict(model_config),training={'optimizer':'scratch-adamw','batch_size':2},
                       corpus_path=str(path))
    out=tmp_path/'study'
    first=Study(config,out).run()
    assert first['optimizer_updates']==15
    (out/'summary.json').unlink()
    def no_train(*a,**k):
        raise AssertionError('Cached TPE trial was retrained')
    from llm_tuning.training import Trainer
    monkeypatch.setattr(Trainer,'train_to',no_train)
    assert Study(config,out).run()==first
