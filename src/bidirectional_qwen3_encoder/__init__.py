"""Bidirectional encoders built from Qwen3 decoder models.

The LLM2Vec decoder-to-encoder conversion in three steps:

1. MNTP: train a ``BidirectionalQwen3ModelForMNTP`` with ``MNTP`` and
   ``MNTPCollator``. Saves a ``BidirectionalQwen3Model`` encoder.
2. Conversion: ``SentenceTransformerConverter`` turns the encoder into
   a pooled, normalized SentenceTransformer.
3. SimCSE: train the SentenceTransformer with ``SimCSE``.

Importing this package registers ``BidirectionalQwen3Config`` and
``BidirectionalQwen3Model`` with ``AutoConfig`` and ``AutoModel``.
"""

from importlib.metadata import version

from bidirectional_qwen3_encoder.llm2vec import (
    MNTP,
    STS_EVALUATOR_NAME,
    MNTPCollator,
    PoolingStrategies,
    SentenceTransformerConverter,
    SimCSE,
)
from bidirectional_qwen3_encoder.model import (
    BidirectionalQwen3Config,
    BidirectionalQwen3Model,
    BidirectionalQwen3ModelForMNTP,
)

__version__ = version("bidirectional-qwen3-encoder")

__all__ = [
    "MNTP",
    "STS_EVALUATOR_NAME",
    "BidirectionalQwen3Config",
    "BidirectionalQwen3Model",
    "BidirectionalQwen3ModelForMNTP",
    "MNTPCollator",
    "PoolingStrategies",
    "SentenceTransformerConverter",
    "SimCSE",
    "__version__",
]
