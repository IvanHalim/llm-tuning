"""Inspectable learning implementations; dense real tensors/arrays only.

NumpyOptimizer exposes the SGD -> momentum -> AdaGrad/RMSProp -> Adam/AdamW
progression. ScratchAdamW uses PyTorch's generic Optimizer container for parameter
groups and serialization, but implements its own updates, not torch.optim.AdamW.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class OptimizerConfig:
    method: str = "adamw"
    lr: float = 0.01
    momentum: float = 0.9
    beta1: float = 0.9
    beta2: float = 0.999
    rho: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 0.0

    def __post_init__(self):
        if self.method not in {"sgd", "momentum", "adagrad", "rmsprop", "adam", "adamw"}:
            raise ValueError("Unknown optimizer")
        if not all(math.isfinite(v) for v in (self.lr, self.momentum, self.beta1, self.beta2,
                                             self.rho, self.eps, self.weight_decay)):
            raise ValueError("Optimizer settings must be finite")
        if self.lr < 0 or self.eps <= 0 or self.weight_decay < 0:
            raise ValueError("Require lr >= 0, eps > 0, weight_decay >= 0")
        if not all(0 <= v < 1 for v in (self.momentum, self.beta1, self.beta2, self.rho)):
            raise ValueError("Moment decay coefficients must be in [0, 1)")


class NumpyOptimizer:
    """One float64 parameter array; returns new weights and an observable step trace.

    All methods except AdamW interpret weight_decay as coupled L2 regularization.
    Momentum uses v = momentum*v + gradient (no dampening/Nesterov).
    RMSProp is uncentered, no momentum; epsilon is OUTSIDE the square root.
    """
    def __init__(self, config: OptimizerConfig):
        self.config = config
        self.step_count = 0
        self.m = self.v = None
        self.last = {}

    def step(self, parameters, gradient):
        p = np.array(parameters, dtype=np.float64, copy=True)
        g = np.array(gradient, dtype=np.float64, copy=True)
        if p.shape != g.shape or not np.isfinite(p).all() or not np.isfinite(g).all():
            raise ValueError("Parameters and gradients must have matching shapes and finite values")
        if self.m is not None and p.shape != self.m.shape:
            raise ValueError("Parameter shape changed; use a new optimizer")
        if self.m is None:
            self.m, self.v = np.zeros_like(p), np.zeros_like(p)
        c = self.config
        if c.method != "adamw":
            g += c.weight_decay * p
        self.step_count += 1
        t = self.step_count
        mhat, vhat = None, None
        if c.method == "sgd":
            direction = g
        elif c.method == "momentum":
            self.m = c.momentum * self.m + g
            direction = self.m
        elif c.method == "adagrad":
            self.v += g * g
            direction = g / (np.sqrt(self.v) + c.eps)
        elif c.method == "rmsprop":
            self.v = c.rho * self.v + (1 - c.rho) * g * g
            direction = g / (np.sqrt(self.v) + c.eps)
        else:
            self.m = c.beta1 * self.m + (1 - c.beta1) * g
            self.v = c.beta2 * self.v + (1 - c.beta2) * g * g
            mhat = self.m / (1 - c.beta1**t)
            vhat = self.v / (1 - c.beta2**t)
            direction = mhat / (np.sqrt(vhat) + c.eps)
        decay_delta = -c.lr * c.weight_decay * p if c.method == "adamw" else np.zeros_like(p)
        gradient_delta = -c.lr * direction
        updated = p + decay_delta + gradient_delta
        self.last = {"step": t, "gradient": g.copy(), "m": self.m.copy(), "v": self.v.copy(),
                     "m_hat": None if mhat is None else mhat.copy(),
                     "v_hat": None if vhat is None else vhat.copy(),
                     "gradient_delta": gradient_delta.copy(), "decay_delta": decay_delta.copy(),
                     "parameters": updated.copy()}
        return updated


class ScratchAdamW(torch.optim.Optimizer):
    """Dense real AdamW with explicit moments and per-parameter bias correction.

    No AMSGrad, fused/foreach kernels, complex/sparse gradients, or AMP integration.
    A parameter with grad=None is skipped, including weight decay and its step count.
    A zero gradient tensor still advances the moments and applies weight decay.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        for group in self.param_groups:
            self._validate(group)

    @staticmethod
    def _validate(group):
        OptimizerConfig(lr=group["lr"], beta1=group["betas"][0], beta2=group["betas"][1],
                        eps=group["eps"], weight_decay=group["weight_decay"])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            self._validate(group)
            lr, decay, eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                grad = parameter.grad
                if grad.is_sparse or parameter.is_complex():
                    raise ValueError("ScratchAdamW supports dense real parameters/gradients only")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]
                # The penalty does not enter either moving average.
                parameter.mul_(1 - lr * decay)
                # m + (1-beta1)*(grad-m) is the first-moment recurrence.
                m.lerp_(grad, 1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                # Fold the first bias correction into the scalar step size.
                # This follows the eager PyTorch ordering in finite precision.
                step_size = lr / (1 - beta1**t)
                denominator = (v.sqrt() / (1 - beta2**t)**0.5).add_(eps)
                parameter.addcdiv_(m, denominator, value=-step_size)
        return loss


def softmax_cross_entropy(logits, targets):
    """Stable mean CE and its analytic gradient w.r.t. logits for a small batch."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets)
    if (z.ndim != 2 or not len(z) or not z.shape[1] or y.shape != (len(z),)
            or not np.issubdtype(y.dtype, np.integer) or not np.isfinite(z).all()
            or (y < 0).any() or (y >= z.shape[1]).any()):
        raise ValueError("Expected finite logits[N,C] and integer class targets[N]")
    shifted = z - z.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(exponentials.sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(len(y)), y].mean()
    grad = probabilities.copy()
    grad[np.arange(len(y)), y] -= 1
    grad /= len(y)
    return float(loss), grad


def finite_difference(function, parameters, eps=1e-6):
    """Central finite differences for checking small educational examples."""
    p = np.array(parameters, dtype=float, copy=True)
    if not np.isfinite(eps) or eps <= 0 or not np.isfinite(p).all():
        raise ValueError("Finite parameters and positive epsilon required")
    grad = np.empty_like(p)
    for index in np.ndindex(p.shape):
        high, low = p.copy(), p.copy()
        high[index] += eps
        low[index] -= eps
        grad[index] = (function(high) - function(low)) / (2 * eps)
    return grad
