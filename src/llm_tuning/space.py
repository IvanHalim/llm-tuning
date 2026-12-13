"""Mixed search spaces, logarithmic scales, and one-hot categorical GP features."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np


@dataclass(frozen=True)
class Dimension:
    kind: str
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple = ()

    def __post_init__(self):
        if self.kind == "categorical":
            if not self.choices or len(set(self.choices)) != len(self.choices):
                raise ValueError("Categorical choices must be nonempty and distinct")
            if self.log:
                raise ValueError("Categorical dimensions cannot use log scale")
        elif self.kind in {"float", "int"}:
            if (self.low is None or self.high is None or not math.isfinite(self.low)
                    or not math.isfinite(self.high) or self.high <= self.low
                    or (self.log and self.low <= 0)):
                raise ValueError("Invalid numeric bounds")
            if self.kind == "int" and (int(self.low) != self.low or int(self.high) != self.high):
                raise ValueError("Integer bounds must be integers")
        else:
            raise ValueError(f"Unknown dimension: {self.kind}")

    def sample(self, rng):
        if self.kind == "categorical":
            return self.choices[int(rng.integers(len(self.choices)))]
        if self.kind == "int" and not self.log:
            return int(rng.integers(int(self.low), int(self.high) + 1))
        value = (math.exp(rng.uniform(math.log(self.low), math.log(self.high))) if self.log
                 else rng.uniform(self.low, self.high))
        return int(round(value)) if self.kind == "int" else float(value)

    def encode(self, value):
        if self.kind == "categorical":
            if value not in self.choices:
                raise ValueError("Value outside categorical choices")
            return [float(value == c) for c in self.choices]
        if not self.low <= value <= self.high or (self.kind == "int" and int(value) != value):
            raise ValueError("Value outside numeric bounds/type")
        lo, hi, x = (np.log([self.low, self.high, value]) if self.log
                     else (self.low, self.high, value))
        return [float((x - lo) / (hi - lo))]

    def grid(self, points=3):
        if points < 2:
            raise ValueError("Grid needs at least two points per numeric dimension")
        if self.kind == "categorical":
            return list(self.choices)
        values = (np.geomspace(self.low, self.high, points) if self.log
                  else np.linspace(self.low, self.high, points))
        return list(dict.fromkeys(int(round(v)) if self.kind == "int" else float(v) for v in values))


class SearchSpace:
    def __init__(self, dimensions: dict[str, Dimension]):
        if not dimensions:
            raise ValueError("Search space cannot be empty")
        self.dimensions = dict(dimensions)

    @classmethod
    def from_dict(cls, data):
        # Manifests can be serialized with sorted keys. Equivalent JSON objects
        # must consume random draws in the same order when a run resumes.
        return cls({k: Dimension(**{**data[k], "choices": tuple(data[k].get("choices", ()))})
                    for k in sorted(data)})

    def sample(self, rng):
        return {name: dim.sample(rng) for name, dim in self.dimensions.items()}

    def encode(self, params):
        if set(params) != set(self.dimensions):
            raise ValueError("Configuration keys differ from search space")
        return np.array([x for name, dim in self.dimensions.items() for x in dim.encode(params[name])])

    def grid(self, points=3):
        for values in product(*(d.grid(points) for d in self.dimensions.values())):
            yield dict(zip(self.dimensions, values))

    def validate(self, params):
        self.encode(params)


class ConditionalSpace:
    """One selector with branch-specific, active-only parameter dictionaries."""
    def __init__(self, selector, branches):
        if not isinstance(selector, str) or not branches or any(selector in b.dimensions for b in branches.values()):
            raise ValueError("Conditional space needs a separate selector and nonempty branches")
        self.selector, self.branches = selector, branches

    def validate(self, params):
        branch = params.get(self.selector)
        if branch not in self.branches:
            raise ValueError("Unknown conditional branch")
        self.branches[branch].validate({k: v for k, v in params.items() if k != self.selector})


def parse_space(spec):
    if "branches" in spec or "selector" in spec:
        if set(spec) != {"selector", "branches"}:
            raise ValueError("Conditional space requires selector and branches")
        return ConditionalSpace(spec["selector"], {
            k: SearchSpace.from_dict(spec["branches"][k]) for k in sorted(spec["branches"])})
    return SearchSpace.from_dict(spec)


DEFAULT_SPACE = {"learning_rate": {"kind": "float", "low": 0.0003, "high": 0.01, "log": True},
                 "weight_decay": {"kind": "float", "low": 0.0001, "high": 0.1, "log": True}}
