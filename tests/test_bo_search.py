import math

import numpy as np
import pytest

from llm_tuning.bo import GaussianProcess, expected_improvement
from llm_tuning.search import budgets, hyperband_brackets, run_search
from llm_tuning.space import Dimension, SearchSpace


def test_gp_against_direct_conditioning():
    x = np.array([[0.0], [0.4], [1.0]])
    y = np.array([2.0, -1.0, 3.0])
    query = np.array([[0.2], [0.8]])
    gp = GaussianProcess(noise=0.01).fit(x,y)
    k = gp.kernel(x,x) + 0.010000001 * np.eye(3)
    cross = gp.kernel(query,x)
    expected_mu = y.mean() + cross @ np.linalg.solve(k, y-y.mean())
    expected_var = (1 - np.diag(cross @ np.linalg.solve(k,cross.T))) * y.var()
    mu,std = gp.predict(query)
    np.testing.assert_allclose(mu, expected_mu, atol=1e-10)
    np.testing.assert_allclose(std**2, expected_var, atol=1e-10)


def test_gp_duplicate_and_constant_observations_stable():
    gp = GaussianProcess(noise=0).fit([[0],[0],[1]], [2,2,2])
    mu,std = gp.predict([[0],[0.5]])
    assert np.isfinite(std).all()
    np.testing.assert_allclose(mu, [2,2])


def test_ei_minimization_and_zero_variance_limit():
    assert expected_improvement([0], [1], 0, xi=0)[0] == pytest.approx(1/math.sqrt(2*math.pi))
    np.testing.assert_allclose(expected_improvement([-2,2], [0,0], 0, xi=0), [2,0])
    values = expected_improvement([-1,1], [0.5,0.5], 0)
    assert values[0] > values[1]


def test_ei_matches_monte_carlo_expectation():
    rng = np.random.default_rng(3)
    mu,std,best = 0.4,0.7,0.2
    empirical = np.maximum(best-rng.normal(mu,std,500000),0).mean()
    assert expected_improvement(mu,std,best,xi=0) == pytest.approx(empirical, abs=0.002)


def test_log_scale_and_one_hot():
    space = SearchSpace({"lr": Dimension("float", 1e-4, 1e-2, True),
                         "mode": Dimension("categorical", choices=("x","y","z"))})
    np.testing.assert_allclose(space.encode({"lr":1e-3,"mode":"y"}), [.5,0,1,0])
    assert len(list(space.grid(3))) == 9


@pytest.mark.parametrize("args", [(0,9,3),(10,9,3),(1,9,1)])
def test_bad_budgets(args):
    with pytest.raises(ValueError):
        budgets(*args)


def test_sh_continues_same_trials_to_full_budget():
    space=SearchSpace({"x":Dimension("float",0,1)})
    calls=[]
    def objective(t,p,b):
        calls.append((t,b))
        return p["x"] + 1/b
    rows=run_search("successive-halving",space,objective,trials=9,min_steps=2,max_steps=18,eta=3)
    assert [sum(b==r for _,b in calls) for r in [2,6,18]] == [9,3,1]
    for trial in {t for t,_ in calls}:
        bs=[b for t,b in calls if t==trial]
        assert bs==sorted(bs)
    assert min(r["score"] for r in rows if r["budget"]==18) < 0.3


def test_hyperband_brackets_have_full_budget_finalists():
    assert hyperband_brackets(1,9,3)==[(2,9,[1,3,9]),(1,5,[3,9]),(0,3,[9])]
    assert all(rs[-1]==10 for _,_,rs in hyperband_brackets(2,10,3))


@pytest.mark.parametrize("method", ["grid","random","bayes","hyperband"])
def test_search_is_reproducible_and_finds_quadratic(method):
    space=SearchSpace({"x":Dimension("float",-1,1)})
    def objective(t,p,b):
        return (p["x"]-.2)**2
    kwargs=dict(trials=12,min_steps=1,max_steps=3,seed=1)
    first=run_search(method,space,objective,**kwargs)
    second=run_search(method,space,objective,**kwargs)
    assert first==second
    assert min(r["score"] for r in first)<0.07
