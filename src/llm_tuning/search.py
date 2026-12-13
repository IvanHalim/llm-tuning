"""Serial search policies; every resource argument is a cumulative update budget."""
from __future__ import annotations

import math

import numpy as np

from .bo import suggest
from .space import ConditionalSpace
from .tpe import ConditionalTPE, IndependentTPE


def budgets(min_steps: int, max_steps: int, eta: int) -> list[int]:
    if min_steps < 1 or max_steps < min_steps or eta < 2:
        raise ValueError("Require 1 <= min_steps <= max_steps and eta >= 2")
    values = [min_steps]
    while values[-1] < max_steps:
        values.append(min(max_steps, values[-1] * eta))
    return values


def halving(objective, configurations, rungs, *, eta=3, prefix="sh"):
    active = [(f"{prefix}-{i:04d}", p) for i, p in enumerate(configurations)]
    results = []
    for rung in rungs:
        scored = [(objective(trial_id, params, rung), trial_id, params) for trial_id, params in active]
        # Stable trial IDs break exact ties deterministically.
        scored.sort(key=lambda row: (row[0], row[1]))
        results.extend({"trial_id": trial_id, "params": p, "budget": rung, "score": value}
                       for value, trial_id, p in scored)
        active = [(trial_id, p) for _, trial_id, p in scored[:max(1, math.ceil(len(scored) / eta))]]
    return results


def hyperband_brackets(min_steps, max_steps, eta):
    budgets(min_steps, max_steps, eta)
    smax = int(math.floor(math.log(max_steps / min_steps, eta) + 1e-10))
    brackets = []
    for s in range(smax, -1, -1):
        n = math.ceil((smax + 1) / (s + 1) * eta**s)
        rungs = [max(min_steps, int(max_steps / eta**(s - i))) for i in range(s + 1)]
        rungs[-1] = max_steps
        brackets.append((s, n, rungs))
    return brackets


def make_tpe(space, options):
    if isinstance(space, ConditionalSpace):
        return ConditionalTPE(space.branches, selector=space.selector, **options)
    return IndependentTPE(space, **options)


def _run_optuna(space, objective, trials, budget, seed):
    try:
        import optuna
    except ImportError as error:
        raise RuntimeError("Install the optuna extra to use method=optuna") from error
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=4), pruner=optuna.pruners.NopPruner())
    rows = []
    def measure(trial):
        params = {}
        for name, dim in space.dimensions.items():
            if dim.kind == "categorical":
                params[name] = trial.suggest_categorical(name, dim.choices)
            elif dim.kind == "int":
                params[name] = trial.suggest_int(name, int(dim.low), int(dim.high), log=dim.log)
            else:
                params[name] = trial.suggest_float(name, dim.low, dim.high, log=dim.log)
        trial_id = f"optuna-{trial.number:04d}"
        score = objective(trial_id, params, budget)
        rows.append({"trial_id": trial_id, "params": params, "budget": budget, "score": score})
        return score
    study.optimize(measure, n_trials=trials, n_jobs=1)
    return rows


def run_search(method, space, objective, *, trials=8, max_steps=60, min_steps=10,
               eta=3, seed=17, grid_points=3, tpe_options=None):
    """Return validation observations; objective never receives a test metric.

    Hyperband controls its own number of configurations. Grid evaluates the full
    Cartesian product. All other policies here use the supplied trial count.
    """
    if trials < 1:
        raise ValueError("trials must be positive")
    rungs = budgets(min_steps, max_steps, eta)
    if isinstance(space, ConditionalSpace) and method != "tpe":
        raise ValueError("Conditional spaces require method=tpe")
    if tpe_options and method != "tpe":
        raise ValueError("tpe_options require method=tpe")
    rng = np.random.default_rng(seed)
    if method == "optuna":
        return _run_optuna(space, objective, trials, max_steps, seed)
    if method == "successive-halving":
        return halving(objective, [space.sample(rng) for _ in range(trials)], rungs, eta=eta)
    if method == "hyperband":
        rows = []
        for s, n, rs in hyperband_brackets(min_steps, max_steps, eta):
            rows += halving(objective, [space.sample(rng) for _ in range(n)], rs,
                            eta=eta, prefix=f"hb{s}")
        return rows
    if method not in {"grid", "random", "bayes", "tpe"}:
        raise ValueError(f"Unsupported search method: {method}")
    rows, parameters, scores = [], [], []
    grid = list(space.grid(grid_points)) if method == "grid" else None
    tpe = make_tpe(space, tpe_options or {}) if method == "tpe" else None
    for i in range(len(grid) if grid is not None else trials):
        if grid is not None:
            p = grid[i]
        elif tpe is not None:
            p = tpe.suggest(parameters, scores, rng)
        elif method == "bayes":
            p = suggest(space, parameters, scores, rng)
        else:
            p = space.sample(rng)
        trial_id = f"{method}-{i:04d}"
        score = float(objective(trial_id, p, max_steps))
        rows.append({"trial_id": trial_id, "params": p, "budget": max_steps, "score": score})
        parameters.append(p)
        scores.append(score)
    return rows
