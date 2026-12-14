"""Convert a Qwen3 checkpoint into a bidirectional SentenceTransformer.

Example:
    python scripts/to_st.py -m models/MNTP-Qwen3-0.6B -a sdpa -l 512
"""

import argparse
from pathlib import Path
from typing import Literal

import torch

from bidirectional_qwen3_encoder import (
    PoolingStrategies,
    SentenceTransformerConverter,
)


def run_to_st(
    model_id: str,
    attention: Literal["eager", "sdpa", "flash_attention_2"],
    pooling: PoolingStrategies = PoolingStrategies.MEAN,
    normalize: bool = True,
    seq_length: int | None = None,
    out_dir: Path | None = None,
    dtype: str = "bfloat16",
) -> None:
    """Converts a Qwen3 checkpoint into a SentenceTransformer.

    Builds ``Transformer`` -> ``Pooling`` -> optional ``Normalize`` on a
    ``BidirectionalQwen3Model`` backbone and saves it to ``out_dir``.

    Args:
        model_id: HuggingFace ID or path to the model, e.g. an MNTP
            output directory
        attention: Attention implementation
        pooling: Pooling strategy over token embeddings
        normalize: Whether to append a ``Normalize`` module
        seq_length: Maximum sequence length. Model default if None
        out_dir: Output directory for the SentenceTransformer. Defaults
            to ``./models/ST-<name>``, where ``<name>`` is the part of
            ``model_id`` after the last ``/``
        dtype: Name of the torch dtype the model is loaded in

    Raises:
        TypeError: If ``dtype`` is not a torch dtype
    """
    torch_dtype = getattr(torch, dtype, None)
    if not isinstance(torch_dtype, torch.dtype):
        raise TypeError(f"Unknown torch dtype {dtype!r}.")

    if not out_dir:
        model_name = model_id.rstrip("/").rsplit("/", 1)[-1]
        out_dir = Path.joinpath(Path.cwd(), "models", f"ST-{model_name}")

    SentenceTransformerConverter(
        model_id=model_id,
        attention=attention,
        pooling=pooling,
        normalize=normalize,
        seq_length=seq_length,
        out_dir=out_dir,
        dtype=torch_dtype,
    ).convert()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert a Qwen3 checkpoint into a SentenceTransformer."
    )

    parser.add_argument(
        "-m",
        "--model_id",
        type=str,
        required=True,
        help="HuggingFace ID or path to the model, e.g. an MNTP output.",
    )
    parser.add_argument(
        "-a",
        "--attention",
        type=str,
        choices=["eager", "sdpa", "flash_attention_2"],
        required=True,
        help="Attention implementation.",
    )
    parser.add_argument(
        "-l",
        "--seq_length",
        type=int,
        default=None,
        help="Maximum sequence length. Model default if omitted.",
    )
    parser.add_argument(
        "-p",
        "--pooling",
        type=PoolingStrategies,
        choices=list(PoolingStrategies),
        default=PoolingStrategies.MEAN,
        help="Pooling strategy over token embeddings.",
    )
    parser.add_argument(
        "--no_normalize",
        dest="normalize",
        action="store_false",
        help="Do not append a Normalize module.",
    )
    parser.add_argument(
        "-o",
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory for the SentenceTransformer.",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Model dtype.")

    args = parser.parse_args()
    run_to_st(**vars(args))
