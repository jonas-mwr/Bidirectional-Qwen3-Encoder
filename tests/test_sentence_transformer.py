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

from bidirectional_qwen3_encoder import (
    BidirectionalQwen3Model,
    SentenceTransformerConverter,
)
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
        cls.checkpoint = save_tiny_qwen3(tmp / "qwen3")
        cls.out_dir = tmp / "st"

        SentenceTransformerConverter(
            model_id=str(cls.checkpoint),
            attention="sdpa",
            seq_length=MAX_SEQ_LENGTH,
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
        self.assertIsInstance(transformer.auto_model, BidirectionalQwen3Model)


if __name__ == "__main__":
    unittest.main()
