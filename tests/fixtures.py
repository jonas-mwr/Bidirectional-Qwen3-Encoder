"""Shared helpers: a tiny random Qwen3 and the real Qwen3 tokenizer."""

from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerBase,
    Qwen3Config,
    Qwen3ForCausalLM,
)

TOKENIZER_ID = "Qwen/Qwen3-0.6B"

# Sliding window is enabled so the bidirectional override has an effect.
TINY_CONFIG = {
    "vocab_size": 151936,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 128,
    "use_sliding_window": True,
    "sliding_window": 4,
    "max_window_layers": 1,
    "tie_word_embeddings": True,
}


def load_tokenizer(**kwargs: object) -> PreTrainedTokenizerBase:
    """Load the Qwen3 tokenizer (no model weights)."""
    return AutoTokenizer.from_pretrained(TOKENIZER_ID, **kwargs)


def save_tiny_qwen3(path: Path) -> Path:
    """Save a randomly initialized causal Qwen3 and its tokenizer.

    Mirrors the real starting point: a stock Qwen3 checkpoint.
    """
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(**TINY_CONFIG)).save_pretrained(path)
    load_tokenizer().save_pretrained(path)

    return path
