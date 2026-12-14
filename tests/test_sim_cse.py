"""Tests for SimCSE data preparation."""

import unittest
from unittest import mock

from datasets import Dataset
from sentence_transformers import SentenceTransformerTrainingArguments

from bidirectional_qwen3_encoder.llm2vec.sim_cse import SimCSE

LONG_TEXT = "a sentence that is clearly longer than the minimum length"
TEXTS = ["", "  short  ", f"  {LONG_TEXT}  "]


class TestSimCSE(unittest.TestCase):
    """Anchor-positive pairs built by ``SimCSE``."""

    def test_prepare_dataset_builds_pairs(self) -> None:
        """Short texts are dropped; each text is its own positive."""
        simcse = SimCSE(
            model=mock.Mock(),
            loss=mock.Mock(),
            training_args=SentenceTransformerTrainingArguments(report_to="none"),
            training_data=Dataset.from_dict({"text": []}),
            min_text_length=32,
        )

        ds = simcse._prepare_dataset(
            Dataset.from_dict({"text": TEXTS, "id": [0, 1, 2]})
        )

        self.assertEqual(ds.column_names, ["anchor", "positive"])
        self.assertEqual(ds["anchor"], [LONG_TEXT])
        self.assertEqual(ds["positive"], [LONG_TEXT])


if __name__ == "__main__":
    unittest.main()
