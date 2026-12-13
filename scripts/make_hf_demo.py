"""Build and briefly pretrain a local GPT-2 from scratch for the offline HF lab."""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from llm_tuning.hf import HFConfig, run_hf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/hf-base"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    initial = args.output / "initial"
    if not (initial / "model.safetensors").exists():
        # The byte alphabet is fixed before any corpus is read.
        special = ["<pad>", "<bos>", "<eos>"]
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab = {token: i for i, token in enumerate(special + alphabet)}
        raw = Tokenizer(models.BPE(vocab, []))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token=special[0],
                                            bos_token=special[1], eos_token=special[2])
        tokenizer.save_pretrained(initial)
        torch.manual_seed(31)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=64, n_layer=1,
                                n_embd=32, n_head=4, pad_token_id=0, bos_token_id=1, eos_token_id=2))
        model.save_pretrained(initial, safe_serialization=True)
    cfg = HFConfig(model_path=str(initial), task="language", mode="full", method="random", trials=1,
                   steps=32, batch_size=4, block_size=64, learning_rate_low=.002, learning_rate_high=.004,
                   seed=31, search_seed=7)
    folder = args.output / "pretrain"
    result = run_hf(cfg, folder)
    print(f"{result['optimizer_updates']} language updates. Base model at {folder / result['model']}")


if __name__ == "__main__":
    main()
