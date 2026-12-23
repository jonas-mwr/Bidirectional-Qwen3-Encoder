"""Conversion of Qwen3 checkpoints into SentenceTransformers.

``SentenceTransformerConverter`` loads a Qwen3 checkpoint, e.g. an MNTP
output or a plain Qwen3 model, as ``BidirectionalQwen3Model`` and
builds a ``Transformer`` -> ``Pooling`` -> optional ``Normalize``
SentenceTransformer from it. The result is the starting point for
SimCSE training.

Examples:
    Convert an MNTP output into a SentenceTransformer::

        from pathlib import Path

        from bidirectional_qwen3_encoder import (
            SentenceTransformerConverter,
        )

        SentenceTransformerConverter(
            model_id="models/MNTP-Qwen3-0.6B",
            attention="sdpa",
            out_dir=Path("models/ST-MNTP-Qwen3-0.6B"),
            seq_length=512,
        ).convert()

    Load the converted model::

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            "models/ST-MNTP-Qwen3-0.6B", trust_remote_code=True
        )
"""

from enum import StrEnum
from pathlib import Path
from typing import Literal

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import (
    Normalize,
    Pooling,
    Transformer,
)
from tokenizers.processors import ByteLevel, Sequence, TemplateProcessing
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from bidirectional_qwen3_encoder.model.bidirectional_qwen3 import (
    BidirectionalQwen3Model,
)


class PoolingStrategies(StrEnum):
    """Supported pooling strategies."""

    MAX = "max"
    MEAN = "mean"
    MEAN_SQRT_LEN_TOKENS = "mean_sqrt_len_tokens"
    WEIGHTED_MEAN = "weightedmean"


class SentenceTransformerConverter:
    """Converts a Qwen3 model into a bidirectional SentenceTransformer.

    The model is ``Transformer`` (``BidirectionalQwen3Model``) ->
    ``Pooling`` -> optional ``Normalize``. Works with LLM2Vec outputs
    and plain Qwen3 checkpoints.

    The saved model loads with ``SentenceTransformer(path)`` with
    ``trust_remote_code=True``: the checkpoint ships its own copy of
    ``bidirectional_qwen3.py``. Inputs are encoded as plain text,
    without the tokenizer's chat template, and end with
    ``<|endoftext|>`` similar to Qwen3-Embedding.

    Args:
        model_id: HuggingFace ID or path to a Qwen3 checkpoint
        attention: Attention implementation
        out_dir: Directory the SentenceTransformer is saved to
        pooling: Pooling strategy over token embeddings
        normalize: Whether to append a ``Normalize`` module
        seq_length: Maximum sequence length. Model default if None
        dtype: Dtype the model is loaded and saved in
    """

    def __init__(
        self,
        model_id: str,
        attention: Literal["eager", "sdpa", "flash_attention_2"],
        out_dir: Path,
        pooling: PoolingStrategies = PoolingStrategies.MEAN,
        normalize: bool = True,
        seq_length: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_id = model_id
        self.attention = attention
        self.out_dir = Path(out_dir)
        self.pooling = pooling
        self.normalize = normalize
        self.seq_length = seq_length
        self.dtype = dtype

    def _stage_bidirectional_checkpoint(self) -> None:
        """Saves the backbone, config and tokenizer to ``out_dir``."""
        backbone = BidirectionalQwen3Model.from_pretrained(
            self.model_id,
            dtype=self.dtype,
            attn_implementation=self.attention,
        )
        backbone.save_pretrained(str(self.out_dir))
        del backbone

        tokenizer = self._add_eos_token(AutoTokenizer.from_pretrained(self.model_id))
        tokenizer = self._add_sep_token(tokenizer)
        tokenizer.save_pretrained(str(self.out_dir))

    @staticmethod
    def _add_eos_token(tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
        """Makes the tokenizer append ``<|endoftext|>`` to every input.

        A single text becomes ``text <|endoftext|>``, a pair becomes
        ``a <|endoftext|> b <|endoftext|>``. Truncation keeps room for
        the EOS.

        Args:
            tokenizer: Fast tokenizer to modify in place

        Returns:
            PreTrainedTokenizerBase: The same tokenizer, for chaining

        Raises:
            ValueError: If the tokenizer has no ``<|endoftext|>`` token
        """
        eos = "<|endoftext|>"
        eos_id = tokenizer.convert_tokens_to_ids(eos)
        if eos_id is None or eos_id == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer has no {eos!r} token to append as EOS.")

        tokenizer.backend_tokenizer.post_processor = Sequence(  # type: ignore
            [
                ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
                TemplateProcessing(
                    single=f"$A {eos}",
                    pair=f"$A {eos} $B {eos}",
                    special_tokens=[(eos, eos_id)],
                ),
            ]
        )

        return tokenizer

    @staticmethod
    def _add_sep_token(tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
        tokenizer.add_special_tokens({"sep_token": "<|sep|>"})

        return tokenizer

    def convert(self) -> None:
        """Builds SentenceTransformer and saves it to ``out_dir``."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._stage_bidirectional_checkpoint()

        transformer = Transformer(
            str(self.out_dir),
            model_kwargs={
                "dtype": self.dtype,
                "attn_implementation": self.attention,
            },
            max_seq_length=self.seq_length,
            modality_config={
                "text": {
                    "method": "forward",
                    "method_output_name": "last_hidden_state",
                }
            },
            module_output_name="token_embeddings",
        )
        if not isinstance(transformer.auto_model, BidirectionalQwen3Model):
            raise TypeError(
                "Expected the staged checkpoint to load as "
                "BidirectionalQwen3Model, got "
                f"{type(transformer.auto_model).__name__}."
            )

        modules: list[torch.nn.Module] = [
            transformer,
            Pooling(
                transformer.get_embedding_dimension(),
                pooling_mode=self.pooling.value,
            ),
        ]
        if self.normalize:
            modules.append(Normalize())

        model = SentenceTransformer(modules=modules)
        model.save(str(self.out_dir))
