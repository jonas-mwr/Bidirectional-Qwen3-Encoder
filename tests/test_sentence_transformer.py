"""Tests for converting Qwen3 checkpoints into SentenceTransformers."""

import tempfile
import unittest
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import (
    Normalize,
    Pooling,
    Transformer,
)
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from bidirectional_qwen3_encoder import BidirectionalQwen3Model
from bidirectional_qwen3_encoder.utils.sentence_transformer import (
    SentenceTransformerConverter,
)
from bidirectional_qwen3_encoder.utils.types import AttentionImplementations
from tests.fixtures import save_tiny_qwen3

MAX_SEQ_LENGTH = 32


class TestSentenceTransformerConverter(unittest.TestCase):
    """Round trip: tiny Qwen3 -> converter -> SentenceTransformer."""

    @classmethod
    def setUpClass(cls) -> None:
        """Convert a tiny Qwen3 checkpoint and reload the result."""
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        checkpoint = save_tiny_qwen3(tmp / "qwen3")
        cls.out_dir = tmp / "st"

        SentenceTransformerConverter(
            name="test",
            model_id=str(checkpoint),
            attn_implementation=AttentionImplementations.EAGER,
            max_seq_length=MAX_SEQ_LENGTH,
            out_dir=cls.out_dir,
            dtype=torch.float32,
        ).convert()
        cls.model = SentenceTransformer(str(cls.out_dir), device="cpu")

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the checkpoints."""
        cls._tmp.cleanup()
        super().tearDownClass()

    def test_reloads_as_bidirectional_backbone(self) -> None:
        """Reloads as Transformer -> mean Pooling -> Normalize."""
        transformer, pooling, normalize = self.model

        self.assertIsInstance(transformer, Transformer)
        self.assertIsInstance(pooling, Pooling)
        self.assertIsInstance(normalize, Normalize)
        self.assertEqual(pooling.pooling_mode, "mean")
        self.assertEqual(self.model.max_seq_length, MAX_SEQ_LENGTH)

        backbone = transformer.auto_model
        self.assertIsInstance(backbone, BidirectionalQwen3Model)
        for layer in backbone.layers:  # type: ignore
            attention = layer.self_attn
            self.assertIsInstance(attention, Qwen3Attention)
            self.assertFalse(attention.is_causal)
            self.assertIsNone(attention.sliding_window)

    @torch.inference_mode()
    def test_encodes_unit_norm_embeddings(self) -> None:
        """Embeddings have the hidden size and unit length."""
        embeddings = self.model.encode(
            ["hello world", "a second sentence"], convert_to_tensor=True
        )

        hidden_size = self.model[0].auto_model.config.hidden_size  # type: ignore
        self.assertEqual(embeddings.shape, (2, hidden_size))
        torch.testing.assert_close(
            embeddings.norm(dim=-1), torch.ones(2), atol=1e-4, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
