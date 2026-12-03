"""Gaussian-process regression and expected improvement without sklearn/Optuna."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import ndtr


class GaussianProcess:
    """Standardized outputs, isotropic RBF kernel, fixed kernel hyperparameters.

    This deliberately inspectable baseline does not fit kernel hyperparameters or
    implement a noise-aware acquisition. noise is observation variance after scaling.
    """
    def __init__(self, length_scale: float = 0.35, noise: float = 1e-4):
        if not np.isfinite(length_scale) or length_scale <= 0 or not np.isfinite(noise) or noise < 0:
            raise ValueError("Invalid GP length scale/noise")
        self.length_scale, self.noise = length_scale, noise

    def kernel(self, a, b):
        distances = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-0.5 * distances / self.length_scale**2)

    def fit(self, x, y):
        self.x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if (self.x.ndim != 2 or len(self.x) == 0 or y.shape != (len(self.x),)
                or not np.isfinite(self.x).all() or not np.isfinite(y).all()):
            raise ValueError("Expected finite X[n,d] and y[n]")
        self.mean = float(y.mean())
        self.scale = max(float(y.std()), 1e-8)
        covariance = self.kernel(self.x, self.x)
        self.chol = np.linalg.cholesky(covariance + (self.noise + 1e-9) * np.eye(len(y)))
        self.alpha = cho_solve((self.chol, True), (y - self.mean) / self.scale)
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Prediction feature dimensions/values are invalid")
        k = self.kernel(x, self.x)
        mu = self.mean + self.scale * k @ self.alpha
        v = solve_triangular(self.chol, k.T, lower=True)
        variance = np.maximum(1.0 - (v * v).sum(axis=0), 0.0) * self.scale**2
        return mu, np.sqrt(variance)


def expected_improvement(mu, sigma, best: float, xi: float = 0.01):
    """EI for MINIMIZATION; zero-variance limit is max(best - mu - xi, 0)."""
    mu, sigma = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or (sigma < 0).any() or xi < 0:
        raise ValueError("Invalid acquisition inputs")
    improvement = best - mu - xi
    safe_sigma = np.maximum(sigma, 1e-15)
    z = improvement / safe_sigma
    ei = improvement * ndtr(z) + sigma * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(sigma > 1e-15, np.maximum(ei, 0), np.maximum(improvement, 0))


def suggest(space, params: list[dict], scores: list[float], rng, *, candidates=256, startup=4):
    if len(params) < startup:
        return space.sample(rng)
    gp = GaussianProcess().fit(np.stack([space.encode(p) for p in params]), scores)
    pool = [space.sample(rng) for _ in range(candidates)]
    # Avoid repeated deterministic evaluations when unseen candidates remain.
    seen = {tuple(space.encode(p)) for p in params}
    pool = [p for p in pool if tuple(space.encode(p)) not in seen] or pool
    mu, std = gp.predict(np.stack([space.encode(p) for p in pool]))
    return pool[int(np.argmax(expected_improvement(mu, std, min(scores))))]
