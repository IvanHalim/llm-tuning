"""CLI entry points. No downloads, telemetry, or remote execution in the default flow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import ByteTokenizer, Corpus
from .inference import DecodingConfig, benchmark, generate, score_decoding
from .model import ModelConfig
from .study import Study, StudyConfig
from .training import Trainer, TrainConfig, load_model
from .utils import atomic_json, environment


def parser():
    p = argparse.ArgumentParser(prog="llm-tuning", description=__doc__)
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads; use before subcommand")
    sub = p.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("pretrain", help="Train a bundled tiny base model")
    pre.add_argument("--output", required=True)
    pre.add_argument("--steps", type=int, default=200)
    pre.add_argument("--seed", type=int, default=42)
    pre.add_argument("--corpus")
    pre.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    study = sub.add_parser("study", help="Run or resume a JSON-configured study")
    study.add_argument("--config", required=True)
    study.add_argument("--output", required=True)
    compare = sub.add_parser("compare", help="Run paired validation studies under a fixed protocol")
    compare.add_argument("--config", required=True)
    compare.add_argument("--output", required=True)
    compare.add_argument("--finalize", action="store_true")
    final = sub.add_parser("finalize", help="Confirm a fixed winner and evaluate the held-out test split")
    final.add_argument("--study", required=True)
    final.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    sample = sub.add_parser("generate", help="Generate from a tiny-model checkpoint")
    sample.add_argument("--checkpoint", required=True)
    sample.add_argument("--prompt", default="The device ")
    sample.add_argument("--temperature", type=float, default=0.8)
    sample.add_argument("--top-k", type=int, default=40)
    sample.add_argument("--top-p", type=float, default=0.95)
    sample.add_argument("--max-new-tokens", type=int, default=64)
    sample.add_argument("--seed", type=int, default=7)
    perf = sub.add_parser("benchmark", help="Measure eager decoding latency and throughput")
    perf.add_argument("--checkpoint", required=True)
    perf.add_argument("--output", required=True)
    perf.add_argument("--repeats", type=int, default=5)
    perf.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    decode = sub.add_parser("decode-study", help="Compare sampling settings on instruction validation examples")
    decode.add_argument("--checkpoint", required=True)
    decode.add_argument("--output", required=True)
    decode.add_argument("--corpus")
    hf = sub.add_parser("hf-study", help="Optional local pretrained model full/LoRA tuning")
    hf.add_argument("--config", required=True)
    hf.add_argument("--output", required=True)
    hf.add_argument("--finalize", action="store_true")
    for command, help_text in {
        "qa-acquire": "Download and verify the pinned SmolLM2 and SQuAD 1.1 files",
        "qa-prepare": "Freeze grouped QA splits, tokenization and protocol offline",
        "qa-pilot": "Run a three-update training-only pilot per mode",
        "qa-train": "Run or resume the QA comparison and freeze validation winners",
        "qa-evaluate": "Verify selected reloads and finalize QA once",
        "qa-search": "Run paired validation-only random and teaching TPE trials",
        "qa-rescore": "Rebuild QA metrics offline from saved generations",
    }.items():
        qa = sub.add_parser(command, help=help_text)
        if command != "qa-rescore":
            qa.add_argument("--source", default="runs/qa-source")
        if command == "qa-prepare":
            qa.add_argument("--config", required=True)
            qa.add_argument("--output", required=True)
        elif command != "qa-acquire":
            qa.add_argument("--study", required=True)
    sub.add_parser("doctor", help="Show versions and runtime without loading optional integrations")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    torch.set_num_threads(args.threads)
    if args.command == "doctor":
        result = environment()
        result["mps_available"] = torch.backends.mps.is_available()
    elif args.command.startswith("qa-"):
        from .qa_study import run
        result = run(args)
    elif args.command == "pretrain":
        out = Path(args.output)
        corpus = Corpus.load(args.corpus)
        worker = Trainer(corpus, ModelConfig(), TrainConfig(max_steps=args.steps, seed=args.seed, device=args.device))
        checkpoint = out / "checkpoint.pt"
        if checkpoint.exists():
            worker.restore(checkpoint)
        result = worker.train_to(args.steps, checkpoint=checkpoint)
        atomic_json(out / "metrics.json", result)
        atomic_json(out / "manifest.json", {"corpus_digest": corpus.digest, "environment": environment(),
                                           "split_protocol": corpus.protocol,
                                           "steps": args.steps, "seed": args.seed})
    elif args.command == "study":
        config = StudyConfig(**json.loads(Path(args.config).read_text()))
        result = Study(config, args.output).run()
    elif args.command == "compare":
        from .comparison import run_comparison
        measured = run_comparison(json.loads(Path(args.config).read_text()), args.output, finalize=args.finalize)
        result = {"arms": measured["arms"], "selection": measured["selection"]}
    elif args.command == "finalize":
        config = StudyConfig(**json.loads((Path(args.study) / "manifest.json").read_text())["config"])
        result = Study(config, args.study).finalize(args.seeds)
    elif args.command == "generate":
        model = load_model(args.checkpoint)
        config = DecodingConfig(args.temperature, args.top_k, args.top_p, args.max_new_tokens)
        result = {"prompt": args.prompt,
                  "continuation": ByteTokenizer().decode(generate(model, args.prompt, config, seed=args.seed)[0])}
    elif args.command == "benchmark":
        model = load_model(args.checkpoint, args.device)
        result = {"environment": environment(), "measurements": benchmark(model, repeats=args.repeats)}
        atomic_json(args.output, result)
    elif args.command == "decode-study":
        corpus = Corpus.load(args.corpus, task="instructions")
        configs = [DecodingConfig(0, 0, 1), DecodingConfig(0.6, 20, 0.9), DecodingConfig(1, 0, 1)]
        result = score_decoding(load_model(args.checkpoint), corpus.splits["validation"], configs)
        atomic_json(args.output, result)
    elif args.command == "hf-study":
        from .hf import HFConfig, run_hf
        result = run_hf(HFConfig(**json.loads(Path(args.config).read_text())), args.output, finalize=args.finalize)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
