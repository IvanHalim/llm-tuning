from dataclasses import replace

import numpy as np
import pytest
import torch

from llm_tuning.optimizers import (NumpyOptimizer, OptimizerConfig, ScratchAdamW,
                                   finite_difference, softmax_cross_entropy)
from llm_tuning.training import Trainer, TrainConfig


@pytest.mark.parametrize("method", ["sgd", "momentum", "adagrad", "rmsprop", "adam", "adamw"])
def test_numpy_updates_match_independent_torch_implementations(method):
    cfg = OptimizerConfig(method=method, lr=.03, weight_decay=.12, eps=1e-7,
                          beta1=.8, beta2=.95, rho=.87, momentum=.7)
    theta = np.array([[1., -3.], [.2, -.5]])
    p = torch.nn.Parameter(torch.tensor(theta, dtype=torch.float64))
    common = dict(lr=cfg.lr, weight_decay=cfg.weight_decay)
    if method in {"sgd", "momentum"}:
        ref = torch.optim.SGD([p], momentum=cfg.momentum if method == "momentum" else 0, **common)
    elif method == "adagrad":
        ref = torch.optim.Adagrad([p], eps=cfg.eps, **common)
    elif method == "rmsprop":
        ref = torch.optim.RMSprop([p], alpha=cfg.rho, eps=cfg.eps, **common)
    else:
        cls = torch.optim.Adam if method == "adam" else torch.optim.AdamW
        ref = cls([p], betas=(cfg.beta1, cfg.beta2), eps=cfg.eps, foreach=False, **common)
    opt = NumpyOptimizer(cfg)
    for grad in np.random.default_rng(11).normal(size=(15, 2, 2)):
        theta = opt.step(theta, grad)
        p.grad = torch.tensor(grad, dtype=torch.float64)
        ref.step()
        np.testing.assert_allclose(theta, p.detach().numpy(), rtol=2e-13, atol=2e-13)


def test_first_adam_step_bias_correction_and_decoupling():
    p, g = np.array([1., -2.]), np.array([.2, -.4])
    opt = NumpyOptimizer(OptimizerConfig(method="adamw", lr=.1, weight_decay=.3))
    result = opt.step(p, g)
    np.testing.assert_allclose(opt.last["m_hat"], g)
    np.testing.assert_allclose(opt.last["v_hat"], g*g)
    np.testing.assert_allclose(result, .97*p - .1*g/(np.abs(g)+1e-8))
    np.testing.assert_allclose(g, [.2, -.4])  # Inputs were not mutated.


def test_adam_l2_and_adamw_are_different():
    p = np.array([1., 10.])
    adam = NumpyOptimizer(OptimizerConfig(method="adam", lr=.1, weight_decay=.2))
    adamw = NumpyOptimizer(OptimizerConfig(method="adamw", lr=.1, weight_decay=.2))
    a, w = adam.step(p, np.zeros(2)), adamw.step(p, np.zeros(2))
    np.testing.assert_allclose(w, [.98, 9.8])
    assert not np.allclose(a, w)
    assert np.all(adam.v > 0) and np.all(adamw.v == 0)


def test_scratch_adamw_matches_torch_with_parameter_groups_and_missing_grads():
    p = [torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64)) for _ in range(2)]
    q = [torch.nn.Parameter(x.detach().clone()) for x in p]
    def groups(weights):
        return [{"params": [weights[0]], "weight_decay": .2},
                {"params": [weights[1]], "weight_decay": 0, "lr": .007}]
    scratch = ScratchAdamW(groups(p), lr=.02, betas=(.85, .97), eps=1e-9)
    ref = torch.optim.AdamW(groups(q), lr=.02, betas=(.85, .97), eps=1e-9, foreach=False)
    for t in range(12):
        for i, (x,y) in enumerate(zip(p,q)):
            gradient = None if i == 1 and t % 3 == 0 else torch.tensor([t*.03, -.2], dtype=torch.float64)
            x.grad = gradient
            y.grad = None if gradient is None else gradient.clone()
        scratch.param_groups[0]["lr"] = ref.param_groups[0]["lr"] = .02 / (t+1)
        scratch.step()
        ref.step()
        for x,y in zip(p,q):
            torch.testing.assert_close(x,y,atol=2e-13,rtol=2e-13)
    assert scratch.state[p[1]]["step"] == 8


def test_none_and_zero_grad_have_different_decay_semantics():
    p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float64))
    opt = ScratchAdamW([p], lr=.1, weight_decay=.2)
    opt.step()
    assert p.item() == 1 and len(opt.state) == 0
    p.grad = torch.zeros_like(p)
    opt.step()
    assert p.item() == pytest.approx(.98)


def test_softmax_gradient_matches_finite_differences_and_autograd():
    z = np.array([[1.,2.,-1.],[.4,-.7,.1]])
    y = np.array([1,0])
    loss, grad = softmax_cross_entropy(z, y)
    numeric = finite_difference(lambda q: softmax_cross_entropy(q,y)[0], z)
    np.testing.assert_allclose(grad,numeric,atol=1e-9)
    tensor = torch.tensor(z,requires_grad=True,dtype=torch.float64)
    ref = torch.nn.functional.cross_entropy(tensor,torch.tensor(y))
    ref.backward()
    assert loss == pytest.approx(ref.item())
    np.testing.assert_allclose(grad,tensor.grad.numpy(),atol=1e-14)
    huge_loss, huge_grad = softmax_cross_entropy([[10000,-10000]], [1])
    assert huge_loss == 20000 and np.isfinite(huge_grad).all()


@pytest.mark.parametrize("values", [{"lr": -1}, {"eps": 0}, {"beta1": 1}, {"rho": float('nan')}])
def test_invalid_optimizer_settings(values):
    with pytest.raises(ValueError):
        OptimizerConfig(**values)


def test_scratch_training_matches_torch_and_resumes(corpus,model_config,tmp_path):
    cfg = TrainConfig(max_steps=8,batch_size=3,seed=17)
    reference = Trainer(corpus,model_config,cfg)
    r = reference.train_to(8)
    cfg = replace(cfg,optimizer="scratch-adamw")
    full = Trainer(corpus,model_config,cfg)
    f = full.train_to(8)
    assert f["validation_nll"] == pytest.approx(r["validation_nll"],abs=2e-6)
    for a,b in zip(full.model.parameters(),reference.model.parameters()):
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    path = tmp_path/"resume.pt"
    partial = Trainer(corpus,model_config,cfg)
    partial.train_to(3,checkpoint=path)
    resumed = Trainer(corpus,model_config,cfg)
    resumed.restore(path)
    resumed.train_to(8)
    for a,b in zip(full.model.parameters(),resumed.model.parameters()):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
