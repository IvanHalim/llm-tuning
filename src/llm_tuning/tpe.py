"""Teaching TPE: explicit density fits, sampling, and log-density-ratio selection.

This is an original, small implementation, not a reproduction of Optuna's sampler.
Continuous kernels are truncated to [0,1], with a uniform prior component. Integer
dimensions use exact smoothed masses (at most 256 values, no log-integer prior).
ConditionalTPE supports one categorical branch selector with active-only children.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from .space import SearchSpace


class Parzen1D:
    """Adaptive truncated Gaussian mixture plus a uniform prior on [0,1]."""
    def __init__(self, observations=(), *, prior_weight=1.0, min_bandwidth=0.03):
        x = np.asarray(observations, dtype=float)
        if (x.ndim != 1 or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any()
                or not np.isfinite(prior_weight) or prior_weight <= 0
                or not 0 < min_bandwidth <= 1):
            raise ValueError("Invalid Parzen observations, prior, or bandwidth")
        self.centers = np.sort(x)
        self.prior_weight = float(prior_weight)
        # Neighbor gaps set local scale; a floor prevents duplicate points collapsing.
        gaps = np.diff(np.r_[0.0, self.centers, 1.0])
        self.bandwidths = np.clip(np.maximum(gaps[:-1], gaps[1:]), min_bandwidth, 1.0)
        self.lower_cdf = ndtr(-self.centers / self.bandwidths)
        self.upper_cdf = ndtr((1 - self.centers) / self.bandwidths)
        self.mass = self.upper_cdf - self.lower_cdf
        self.weights = np.r_[np.ones(len(x)), self.prior_weight] / (len(x) + self.prior_weight)

    def log_pdf(self, values):
        values = np.asarray(values, dtype=float)
        shape = values.shape
        x = values.reshape(-1)
        inside = (x >= 0) & (x <= 1) & np.isfinite(x)
        result = np.full(len(x), -np.inf)
        if inside.any():
            q = x[inside, None]
            z = (q - self.centers) / self.bandwidths
            kernels = (-0.5 * z**2 - np.log(self.bandwidths) - 0.5 * np.log(2*np.pi)
                       - np.log(self.mass) - np.log(len(self.centers) + self.prior_weight))
            prior = np.full((len(q), 1), math.log(self.weights[-1]))
            result[inside] = logsumexp(np.concatenate((kernels, prior), axis=1), axis=1)
        return result.reshape(shape)

    def sample(self, rng, count=1):
        if not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        components = rng.choice(len(self.weights), size=count, p=self.weights)
        draws = rng.random(count)
        mask = components < len(self.centers)
        k = components[mask]
        probabilities = self.lower_cdf[k] + draws[mask] * self.mass[k]
        # Only numerical endpoint protection, not clipping untruncated Gaussian draws.
        probabilities = np.clip(probabilities, np.finfo(float).tiny, 1-np.finfo(float).eps)
        draws[mask] = self.centers[k] + self.bandwidths[k] * ndtri(probabilities)
        return np.clip(draws, 0.0, 1.0)


class CategoricalParzen:
    """Observed counts plus a total prior_weight distributed uniformly over choices."""
    def __init__(self, choices, observations=(), *, prior_weight=1.0):
        self.choices = tuple(choices)
        if (not self.choices or len(set(self.choices)) != len(self.choices)
                or not math.isfinite(prior_weight) or prior_weight <= 0):
            raise ValueError("Distinct choices and a positive prior are required")
        counts = np.full(len(self.choices), prior_weight / len(self.choices))
        for value in observations:
            if value not in self.choices:
                raise ValueError("Observed category is outside the domain")
            counts[self.choices.index(value)] += 1
        self.probabilities = counts / counts.sum()

    def log_prob(self, value):
        if value not in self.choices:
            return -math.inf
        return float(np.log(self.probabilities[self.choices.index(value)]))

    def sample(self, rng):
        return self.choices[int(rng.choice(len(self.choices), p=self.probabilities))]


class ProductDensity:
    """Independent marginals in normalized coordinates; not a correlated joint model.

    For transformed numeric variables, log_prob omits the change-of-variable Jacobian.
    It cancels in log l - log g because both densities use the SAME transformation.
    Do not use this value as a raw-space normalized log density.
    """
    def __init__(self, space: SearchSpace, rows, *, prior_weight=1.0, min_bandwidth=0.03):
        self.space, self.estimators = space, {}
        for row in rows:
            space.encode(row)
        for name, dim in space.dimensions.items():
            values = [r[name] for r in rows]
            if dim.kind == "float":
                self.estimators[name] = Parzen1D([dim.encode(v)[0] for v in values],
                                                prior_weight=prior_weight, min_bandwidth=min_bandwidth)
            else:
                if dim.kind == "int":
                    if dim.log or dim.high - dim.low + 1 > 256:
                        raise ValueError("Teaching TPE supports at most 256 integer values, without log-int priors")
                    choices = tuple(range(int(dim.low), int(dim.high) + 1))
                else:
                    choices = dim.choices
                self.estimators[name] = CategoricalParzen(choices, values, prior_weight=prior_weight)

    def log_prob(self, row):
        self.space.encode(row)
        total = 0.0
        for name, dim in self.space.dimensions.items():
            estimator = self.estimators[name]
            total += (float(estimator.log_pdf(dim.encode(row[name])[0])) if dim.kind == "float"
                      else estimator.log_prob(row[name]))
        return total

    def sample(self, rng):
        row = {}
        for name, dim in self.space.dimensions.items():
            estimator = self.estimators[name]
            if dim.kind == "float":
                u = float(estimator.sample(rng)[0])
                value = (math.exp(math.log(dim.low) + u*(math.log(dim.high)-math.log(dim.low)))
                         if dim.log else dim.low + u*(dim.high-dim.low))
                row[name] = float(np.clip(value, dim.low, dim.high))
            else:
                row[name] = estimator.sample(rng)
        return row


def split_trials(params, scores, fraction=0.25):
    """Stable rank split: lower scores are good; keep both groups nonempty.

    Tied losses are split by observation order. This approximates a strict quantile
    threshold when ties occur; ties contain no evidence that one point is better.
    """
    y = np.asarray(scores, dtype=float)
    if len(params) < 2 or y.shape != (len(params),) or not np.isfinite(y).all():
        raise ValueError("Need at least two finite scored observations")
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between zero and one")
    k = min(max(1, math.ceil(fraction * len(params))), len(params)-1)
    order = np.argsort(y, kind="stable")
    return [params[i] for i in order[:k]], [params[i] for i in order[k:]]


class IndependentTPE:
    """Flat-space TPE with explicit candidate details for notebook inspection."""
    def __init__(self, space, *, startup=4, candidates=64, fraction=0.25,
                 prior_weight=1.0, min_bandwidth=0.03):
        if (not isinstance(startup, int) or startup < 2 or not isinstance(candidates, int)
                or candidates < 1 or not 0 < fraction < 1):
            raise ValueError("Require startup >= 2, candidates >= 1, and 0 < fraction < 1")
        self.space, self.startup, self.candidates, self.fraction = space, startup, candidates, fraction
        self.density_options = dict(prior_weight=prior_weight, min_bandwidth=min_bandwidth)
        self.prior = ProductDensity(space, [], **self.density_options)
        self.last_candidates, self.last_log_ratios = [], np.array([])

    def fit(self, params, scores):
        good, bad = split_trials(params, scores, self.fraction)
        return (ProductDensity(self.space, good, **self.density_options),
                ProductDensity(self.space, bad, **self.density_options))

    def suggest(self, params, scores, rng):
        if np.asarray(scores).shape != (len(params),) or not np.isfinite(scores).all():
            raise ValueError("History needs one finite score per configuration")
        for row in params:
            self.space.encode(row)
        if len(params) < self.startup:
            self.last_candidates, self.last_log_ratios = [], np.array([])
            return self.prior.sample(rng)
        good, bad = self.fit(params, scores)
        self.last_candidates = [good.sample(rng) for _ in range(self.candidates)]
        self.last_log_ratios = np.array([good.log_prob(p)-bad.log_prob(p) for p in self.last_candidates])
        return self.last_candidates[int(np.argmax(self.last_log_ratios))].copy()


class BranchDensity:
    """p(branch) times conditional marginals of that branch's active parameters."""
    def __init__(self, branches, rows, selector, **options):
        self.branches, self.selector = branches, selector
        self.choice = CategoricalParzen(tuple(branches), [r[selector] for r in rows],
                                       prior_weight=options.get("prior_weight", 1.0))
        self.children = {
            branch: ProductDensity(space, [{k: v for k, v in r.items() if k != selector}
                                           for r in rows if r[selector] == branch], **options)
            for branch, space in branches.items()}

    def validate(self, row):
        branch = row.get(self.selector)
        if branch not in self.branches:
            raise ValueError("Unknown conditional branch")
        self.branches[branch].encode({k: v for k, v in row.items() if k != self.selector})

    def sample(self, rng):
        branch = self.choice.sample(rng)
        return {self.selector: branch, **self.children[branch].sample(rng)}

    def log_prob(self, row):
        self.validate(row)
        branch = row[self.selector]
        return self.choice.log_prob(branch) + self.children[branch].log_prob(
            {k: v for k, v in row.items() if k != self.selector})


class ConditionalTPE(IndependentTPE):
    """One-level tree example. Nested trees/shared conditional nodes are not supported.

    This learning API is separate from the fixed-space CLI study. Inactive parameters
    are absent, never filled with arbitrary zeros that contaminate density estimates.
    """
    def __init__(self, branches, *, selector="optimizer", **kwargs):
        if not branches or any(selector in s.dimensions for s in branches.values()):
            raise ValueError("Need branches with a separate selector name")
        super().__init__(next(iter(branches.values())), **kwargs)
        self.branches, self.selector = dict(branches), selector
        self.prior = BranchDensity(self.branches, [], selector, **self.density_options)

    def fit(self, params, scores):
        for row in params:
            self.prior.validate(row)
        good, bad = split_trials(params, scores, self.fraction)
        return (BranchDensity(self.branches, good, self.selector, **self.density_options),
                BranchDensity(self.branches, bad, self.selector, **self.density_options))

    def suggest(self, params, scores, rng):
        if np.asarray(scores).shape != (len(params),) or not np.isfinite(scores).all():
            raise ValueError("History needs one finite score per configuration")
        for row in params:
            self.prior.validate(row)
        if len(params) < self.startup:
            self.last_candidates, self.last_log_ratios = [], np.array([])
            return self.prior.sample(rng)
        good, bad = self.fit(params, scores)
        self.last_candidates = [good.sample(rng) for _ in range(self.candidates)]
        self.last_log_ratios = np.array([good.log_prob(p)-bad.log_prob(p) for p in self.last_candidates])
        return self.last_candidates[int(np.argmax(self.last_log_ratios))].copy()
