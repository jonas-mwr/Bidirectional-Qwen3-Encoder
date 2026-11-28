"""Conversion of Qwen3 checkpoints into SentenceTransformers.

``SentenceTransformerConverter`` loads a Qwen3 checkpoint, e.g. an MNTP
output or a plain Qwen3 model, as ``BidirectionalQwen3Model`` and
builds a ``Transformer`` -> ``Pooling`` -> optional ``Normalize``
SentenceTransformer from it. The result is the starting point for
SimCSE training.

Examples:
    Convert an MNTP output into a SentenceTransformer::

        from bidirectional_qwen3_encoder.utils import (
            sentence_transformer,
        )
        from bidirectional_qwen3_encoder.utils.types import (
            AttentionImplementations,
        )

        converter = sentence_transformer.SentenceTransformerConverter(
            name="qwen3-0.6b-st",
            model_id="models/qwen3-0.6b-mntp",
            attn_implementation=AttentionImplementations.SDPA,
            max_seq_length=512,
        )
        converter.convert()  # saves to ./models/qwen3-0.6b-st

    Load the converted model::

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            "models/qwen3-0.6b-st", trust_remote_code=True
        )
"""

from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import (
    Normalize,
    Pooling,
    Transformer,
)
from transformers import AutoTokenizer

from bidirectional_qwen3_encoder.model.bidirectional_qwen3 import (
    BidirectionalQwen3Model,
)
from bidirectional_qwen3_encoder.utils.types import (
    AttentionImplementations,
    PoolingStrategies,
)


class SentenceTransformerConverter:
    """Converts a Qwen3 model into a bidirectional SentenceTransformer.

    The model is ``Transformer`` (``BidirectionalQwen3Model``) ->
    ``Pooling`` -> optional ``Normalize``. Works with LLM2Vec outputs
    and plain Qwen3 checkpoints.

    The saved model loads with ``SentenceTransformer(path)`` with
    ``trust_remote_code=True``: the checkpoint ships its own copy of
    ``bidirectional_qwen3.py``.
    """

    def __init__(
        self,
        name: str,
        model_id: str,
        attn_implementation: AttentionImplementations,
        pooling: PoolingStrategies = PoolingStrategies.MEAN,
        normalize: bool = True,
        max_seq_length: int | None = None,
        out_dir: Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self._name = name
        self._model_id = model_id
        self._attn_implementation = attn_implementation
        self._pooling = pooling
        self._normalize = normalize
        self._max_seq_length = max_seq_length
        self._out_dir = (
            out_dir if out_dir else Path.joinpath(Path.cwd(), "models", f"{self._name}")
        )
        self._dtype = dtype

    def _stage_bidirectional_checkpoint(self) -> None:
        """Saves the backbone, config and tokenizer to ``out_dir``."""
        backbone = BidirectionalQwen3Model.from_pretrained(
            self._model_id,
            dtype=self._dtype,
            attn_implementation=self._attn_implementation,
        )
        backbone.save_pretrained(str(self._out_dir))
        del backbone

        tokenizer = AutoTokenizer.from_pretrained(self._model_id)
        tokenizer.save_pretrained(str(self._out_dir))

    def convert(self) -> None:
        """Builds SentenceTransformer and saves it to ``out_dir``."""
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._stage_bidirectional_checkpoint()

        transformer = Transformer(
            str(self._out_dir),
            model_kwargs={
                "dtype": self._dtype,
                "attn_implementation": self._attn_implementation.value,
            },
            max_seq_length=self._max_seq_length,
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
                pooling_mode=self._pooling.value,
            ),
        ]
        if self._normalize:
            modules.append(Normalize())

        model = SentenceTransformer(modules=modules)
        model.save(str(self._out_dir))
