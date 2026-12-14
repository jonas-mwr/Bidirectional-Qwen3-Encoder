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
from torch.nn import functional as F

from bidirectional_qwen3_encoder import BidirectionalQwen3Model
from bidirectional_qwen3_encoder.llm2vec.sentence_transformer import (
    SentenceTransformerConverter,
)
from tests.fixtures import load_tokenizer, save_tiny_qwen3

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

    @torch.inference_mode()
    def test_embeddings_match_source_encoder(self) -> None:
        """Embeddings equal normalized mean-pooled source encodings."""
        texts = ["hello world", "a much longer second sentence than the first"]
        embeddings = self.model.encode(texts, convert_to_tensor=True)

        encoder = BidirectionalQwen3Model.from_pretrained(
            self.checkpoint, attn_implementation="eager", dtype=torch.float32
        ).eval()
        batch = load_tokenizer()(texts, padding=True, return_tensors="pt")
        hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        expected = F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)

        torch.testing.assert_close(embeddings, expected, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
