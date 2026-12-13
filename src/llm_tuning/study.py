"""On-disk experiment orchestration, replay/resume, PBT, and Optuna comparison."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, replace
import json
from pathlib import Path
import time

import numpy as np

from .data import Corpus
from .model import ModelConfig
from .search import budgets, make_tpe, run_search
from .space import ConditionalSpace, DEFAULT_SPACE, parse_space
from .training import Trainer, TrainConfig
from .utils import atomic_json, environment, file_sha256, fingerprint, trial_attempt


@dataclass
class StudyConfig:
    method: str = "bayes"
    trials: int = 8
    max_steps: int = 60
    min_steps: int = 10
    eta: int = 3
    seed: int = 17
    grid_points: int = 3
    model: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    space: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_SPACE))
    corpus_path: str | None = None
    task: str = "language"
    base_checkpoint: str | None = None
    tpe_options: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.method not in {"grid", "random", "bayes", "tpe", "successive-halving", "hyperband", "pbt", "optuna"}:
            raise ValueError("Unknown method")
        if self.trials < 1 or self.grid_points < 2:
            raise ValueError("Invalid trial/grid count")
        budgets(self.min_steps, self.max_steps, self.eta)
        if self.method == "pbt" and self.trials < 2:
            raise ValueError("PBT requires at least two workers")
        if self.method == "pbt" and not set(self.space) <= {"learning_rate", "weight_decay"}:
            raise ValueError("PBT supports dynamic learning_rate and weight_decay only")
        allowed = {f.name for f in fields(ModelConfig)} | {f.name for f in fields(TrainConfig)}
        forbidden = {"seed", "device", "max_steps", "vocab_size", "block_size", "mode"}
        space = parse_space(self.space)
        if isinstance(space, ConditionalSpace):
            if self.method != "tpe" or space.selector != "mode" or not set(space.branches) <= {"full", "lora"}:
                raise ValueError("Conditional tiny studies support method=tpe with full/lora mode branches")
            if "lora" in space.branches and not self.base_checkpoint:
                raise ValueError("The LoRA branch requires base_checkpoint")
            if "full" in space.branches and any(k.startswith("lora_") for k in space.branches["full"].dimensions):
                raise ValueError("LoRA parameters are inactive in the full branch")
            names = set().union(*(b.dimensions for b in space.branches.values()))
        else:
            names = set(space.dimensions)
        if not names <= allowed - forbidden:
            raise ValueError("Unsupported search parameter; keep tokenizer/context, seed and mode fixed")
        if "max_steps" in self.training and self.training["max_steps"] != self.max_steps:
            raise ValueError("Set the budget with max_steps at study level")
        if self.method == "tpe":
            make_tpe(space, self.tpe_options)
        elif self.tpe_options:
            raise ValueError("tpe_options require method=tpe")
        ModelConfig(**self.model)
        TrainConfig(**{**self.training, "max_steps": self.max_steps})


class Study:
    def __init__(self, config: StudyConfig, output: str | Path):
        self.config, self.output = config, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.corpus = Corpus.load(config.corpus_path, task=config.task)
        self.space = parse_space(config.space)
        spec = asdict(config)
        # Paths are convenience locators; content identity protects resume.
        spec["corpus_path"] = self.corpus.digest
        spec["split_protocol"] = self.corpus.protocol
        spec["base_checkpoint"] = file_sha256(config.base_checkpoint) if config.base_checkpoint else None
        source_hashes = {p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")}
        spec["implementation"] = fingerprint(source_hashes)
        versions = environment()["packages"]
        spec["versions"] = {k: versions.get(k) for k in ("torch", "numpy", "scipy")}
        if config.method == "optuna":
            spec["versions"]["optuna"] = versions.get("optuna")
        self.signature = fingerprint(spec)
        manifest = self.output / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["signature"] != self.signature:
                raise ValueError("Output directory belongs to a different study; choose a new directory")
        else:
            atomic_json(manifest, {"signature": self.signature, "config": asdict(config),
                                  "implementation_digest": spec["implementation"],
                                  "corpus_digest": self.corpus.digest, "environment": environment(),
                                  "description": self.corpus.description,
                                  "split_protocol": self.corpus.protocol,
                                  "splits": {k: len(v) for k, v in self.corpus.splits.items()}})
        self.events = []

    def trainer(self, params, *, seed=None):
        self.space.validate(params)
        model_keys = {f.name for f in fields(ModelConfig)}
        model = ModelConfig(**{**self.config.model, **{k: v for k, v in params.items() if k in model_keys}})
        training = {**self.config.training, **{k: v for k, v in params.items() if k not in model_keys},
                    "max_steps": self.config.max_steps}
        if seed is not None:
            training["seed"] = seed
        return Trainer(self.corpus, model, TrainConfig(**training), base_checkpoint=self.config.base_checkpoint)

    def objective(self, trial_id, params, budget):
        folder = self.output / "trials" / trial_id
        result_file = folder / f"metrics-{budget}.json"
        identity = fingerprint({"params": params, "budget": budget, "study": self.signature})
        if result_file.exists():
            row = json.loads(result_file.read_text())
            if row["identity"] != identity:
                raise ValueError("Search replay diverged; configuration differs from cached trial")
        else:
            with trial_attempt(folder, trial_id, params, budget):
                trainer = self.trainer(params)
                checkpoint = folder / "checkpoint.pt"
                if checkpoint.exists():
                    trainer.restore(checkpoint)
                # Previous completed rung, rather than last periodic checkpoint, defines
                # cost accounting; resuming halfway does not hide already-computed work.
                previous = sorted(folder.glob("metrics-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
                before = json.loads(previous[-1].read_text()) if previous else {}
                start = time.perf_counter()
                metrics = trainer.train_to(budget, checkpoint=checkpoint)
                row = {"identity": identity, "trial_id": trial_id, "params": params, "budget": budget,
                       "status": "completed", **metrics,
                       "added_steps": budget - before.get("step", 0),
                       "added_target_tokens": metrics["target_tokens"] - before.get("target_tokens", 0),
                       "added_input_slots": metrics["input_slots"] - before.get("input_slots", 0),
                       "added_train_seconds": metrics["train_seconds"] - before.get("train_seconds", 0),
                       "evaluation_and_run_seconds": time.perf_counter() - start}
                atomic_json(result_file, row)
        self.events.append(row)
        return row["validation_nll"]

    def _pbt(self):
        """Synchronous PBT, transactional round snapshots; partial rounds replay safely."""
        rng = np.random.default_rng(self.config.seed)
        configs = [self.space.sample(rng) for _ in range(self.config.trials)]
        workers = [self.trainer(p, seed=self.config.training.get("seed", 42) + i)
                   for i, p in enumerate(configs)]
        state_path = self.output / "pbt-state.json"
        lineage, round_start = [], 0
        rungs = list(range(self.config.min_steps, self.config.max_steps, self.config.min_steps)) + [self.config.max_steps]
        if state_path.exists():
            saved = json.loads(state_path.read_text())
            configs, lineage, self.events = saved["configs"], saved["lineage"], saved["events"]
            round_start = saved["next_round"]
            rng.bit_generator.state = saved["rng"]
            workers = [self.trainer(p, seed=self.config.training.get("seed", 42) + i)
                       for i, p in enumerate(configs)]
            for i, worker in enumerate(workers):
                worker.restore(self.output / saved["checkpoints"][i])
        for round_id in range(round_start, len(rungs)):
            target = rungs[round_id]
            metrics = []
            for i, worker in enumerate(workers):
                before = (worker.step, worker.target_tokens, worker.input_slots, worker.train_seconds)
                with trial_attempt(self.output / "trials" / f"pbt-{i:04d}", f"pbt-{i:04d}", configs[i], target):
                    result = worker.train_to(target)
                metrics.append(result)
                self.events.append({"trial_id": f"pbt-{i:04d}", "params": configs[i].copy(),
                                    "budget": target, "status": "completed", **result,
                                    "added_steps": target - before[0],
                                    "added_target_tokens": result["target_tokens"] - before[1],
                                    "added_input_slots": result["input_slots"] - before[2],
                                    "added_train_seconds": result["train_seconds"] - before[3]})
            if target < self.config.max_steps:
                order = sorted(range(len(workers)), key=lambda i: (metrics[i]["validation_nll"], i))
                count = max(1, len(order) // 4)
                # Donors and recipients are disjoint, so copying cannot cascade.
                for loser in order[-count:]:
                    donor = int(rng.choice(order[:max(1, len(order) // 2)]))
                    new_params = configs[donor].copy()
                    for key, dim in self.space.dimensions.items():
                        if dim.kind == "categorical":
                            new_params[key] = dim.sample(rng)
                        else:
                            value = float(np.clip(new_params[key] * rng.choice([0.8, 1.2]), dim.low, dim.high))
                            new_params[key] = int(round(value)) if dim.kind == "int" else value
                    recipient, parent = workers[loser], workers[donor]
                    recipient.model.load_state_dict(copy.deepcopy(parent.model.state_dict()))
                    recipient.optimizer.load_state_dict(copy.deepcopy(parent.optimizer.state_dict()))
                    recipient.config = replace(recipient.config, **new_params)
                    for group in recipient.optimizer.param_groups:
                        group["weight_decay"] = recipient.config.weight_decay
                    # Recipient retains its independent RNG stream and physical cost counters.
                    configs[loser] = new_params
                    lineage.append({"step": target, "recipient": loser, "donor": donor,
                                    "new_params": new_params})
            checkpoints = []
            for i, worker in enumerate(workers):
                path = Path("pbt-rounds") / f"round-{round_id}" / f"worker-{i}.pt"
                worker.save(self.output / path)
                checkpoints.append(str(path))
            # Commit only after every worker checkpoint exists.
            atomic_json(state_path, {"next_round": round_id + 1, "configs": configs,
                                    "lineage": lineage, "events": self.events,
                                    "checkpoints": checkpoints, "rng": rng.bit_generator.state})
        # Expose final trained states under the common per-trial convention.
        for i, worker in enumerate(workers):
            worker.save(self.output / "trials" / f"pbt-{i:04d}" / "checkpoint.pt")
        atomic_json(self.output / "lineage.json", lineage)

    def run(self) -> dict:
        summary_file = self.output / "summary.json"
        if summary_file.exists():
            if not all((self.output / name).exists() for name in ("report.html", "trials.csv")):
                from .report import write_report
                write_report(self.output)
            return json.loads(summary_file.read_text())
        self.events = []
        if self.config.method == "pbt":
            self._pbt()
        else:
            run_search(self.config.method, self.space, self.objective, trials=self.config.trials,
                       max_steps=self.config.max_steps, min_steps=self.config.min_steps,
                       eta=self.config.eta, seed=self.config.seed, grid_points=self.config.grid_points,
                       tpe_options=self.config.tpe_options)
        finalists = [e for e in self.events if e["budget"] == self.config.max_steps]
        best = min(finalists, key=lambda e: (e["validation_nll"], e["trial_id"]))
        summary = {"method": self.config.method, "best": best,
                   "trials": len({e["trial_id"] for e in self.events}), "evaluations": len(self.events),
                   "optimizer_updates": sum(e["added_steps"] for e in self.events),
                   "target_tokens": sum(e["added_target_tokens"] for e in self.events),
                   "input_slots": sum(e["added_input_slots"] for e in self.events),
                   "train_seconds": sum(e["added_train_seconds"] for e in self.events),
                   "selection": "lowest validation NLL among full-budget states; test untouched",
                   "checkpoint": f"trials/{best['trial_id']}/checkpoint.pt", "signature": self.signature}
        atomic_json(self.output / "events.json", self.events)
        atomic_json(summary_file, summary)
        from .report import write_report
        write_report(self.output)
        return summary

    def finalize(self, seeds=(101, 202, 303)) -> dict:
        """Fix winner first, then retrain independently and evaluate held-out test data.

        PBT is a weight/optimizer trajectory; its final hyperparameters alone do not
        reproduce it. Report that winning checkpoint directly without false seed CIs.
        """
        seeds = tuple(int(s) for s in seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Provide at least one distinct confirmation seed")
        if self.config.method != "pbt" and self.config.training.get("seed", 42) in seeds:
            raise ValueError("Use independent confirmation seeds distinct from the search training seed")
        summary = self.run()
        final_file = self.output / "final-test.json"
        if final_file.exists():
            old = json.loads(final_file.read_text())
            if old["requested_seeds"] != list(seeds):
                raise ValueError("Test was already finalized with different seeds; use the saved report")
            return old
        results = []
        if self.config.method == "pbt":
            from .data import tokenize_records
            from .training import evaluate, load_model
            model = load_model(self.output / summary["checkpoint"])
            metric = evaluate(model, tokenize_records(self.corpus.splits["test"], model.config.block_size))
            if all("response" in row for row in self.corpus.splits["test"]):
                from .inference import greedy_action_score
                metric.update(greedy_action_score(model, self.corpus.splits["test"]))
            results.append({"seed": None, **metric})
        else:
            for seed in seeds:
                checkpoint = self.output / "confirmation" / f"seed-{seed}.pt"
                worker = self.trainer(summary["best"]["params"], seed=seed)
                if checkpoint.exists():
                    worker.restore(checkpoint)
                worker.train_to(self.config.max_steps, checkpoint=checkpoint)
                results.append({"seed": seed, **worker.evaluate_test()})
        losses = np.array([r["nll"] for r in results])
        result = {"requested_seeds": list(seeds), "runs": results, "mean_test_nll": float(losses.mean()),
                  "sample_sd_test_nll": float(losses.std(ddof=1)) if len(losses) > 1 else None,
                  "note": "Variation across training seeds on one fixed test split; not dataset uncertainty.",
                  "pbt_checkpoint_only": self.config.method == "pbt"}
        atomic_json(final_file, result)
        return result
