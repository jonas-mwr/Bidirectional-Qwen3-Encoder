"""Tests for SimCSE data preparation."""

import unittest
from unittest import mock

from datasets import Dataset, DatasetDict
from sentence_transformers import SentenceTransformerTrainingArguments

from bidirectional_qwen3_encoder.llm2vec.settings import (
    SimCSELossConfig,
    TextDatasetConfig,
)
from bidirectional_qwen3_encoder.llm2vec.sim_cse import SimCSE

LONG_TEXT = "a sentence that is clearly longer than the minimum length"
TEXTS = ["", "  short  ", f"  {LONG_TEXT}  "]


class TestSimCSE(unittest.TestCase):
    """Anchor-positive pairs built by ``SimCSE``."""

    def test_load_dataset_builds_pairs(self) -> None:
        """Short texts are dropped; each text is its own positive."""
        split = Dataset.from_dict({"text": TEXTS})
        raw = DatasetDict({"train": split, "validation": split})
        simcse = SimCSE(
            name="test",
            model_id="unused",
            loss_config=SimCSELossConfig(),
            dataset_config=TextDatasetConfig(dataset_id="unused"),
            training_args=SentenceTransformerTrainingArguments(report_to="none"),
            min_text_length=32,
        )

        with mock.patch(
            "bidirectional_qwen3_encoder.llm2vec.sim_cse.load_dataset",
            return_value=raw,
        ):
            ds = simcse._load_dataset()

        for name in ("train", "validation"):
            with self.subTest(split=name):
                self.assertEqual(ds[name].column_names, ["anchor", "positive"])
                self.assertEqual(ds[name]["anchor"], [LONG_TEXT])
                self.assertEqual(ds[name]["positive"], [LONG_TEXT])


if __name__ == "__main__":
    unittest.main()
