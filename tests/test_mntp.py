"""Tests for the MNTP collator and MNTP data preparation."""

import unittest

import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase, TrainingArguments

from bidirectional_qwen3_encoder.llm2vec.mntp import MNTP, MNTPCollator
from bidirectional_qwen3_encoder.llm2vec.settings import MNTPConfig
from tests.fixtures import load_tokenizer

MASK_TOKEN = "_"
SEEDS = range(10)

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Paris is the capital of France and its largest city by far.",
    "<|im_start|>user\nWhat is MNTP?<|im_end|>",
    "hi",
    "<|im_start|><|im_end|>",
    "Short one.",
]


def load_mntp_tokenizer(padding_side: str) -> PreTrainedTokenizerBase:
    """Load the Qwen3 tokenizer with a mask token."""
    tokenizer = load_tokenizer(padding_side=padding_side)
    tokenizer.mask_token = MASK_TOKEN

    return tokenizer


class TestMNTPCollator(unittest.TestCase):
    """Target selection and corruption of ``MNTPCollator``."""

    @classmethod
    def setUpClass(cls) -> None:
        """Tokenize ``TEXTS`` and find rows with eligible tokens."""
        super().setUpClass()

        cls.tokenizers = {side: load_mntp_tokenizer(side) for side in ("right", "left")}
        tokenizer = cls.tokenizers["right"]
        cls.special_ids = set(tokenizer.all_special_ids)
        cls.examples = [tokenizer(text) for text in TEXTS]

        cls.has_eligible = [
            any(token not in cls.special_ids for token in example["input_ids"][1:])
            for example in cls.examples
        ]

        assert any(cls.has_eligible) and not all(cls.has_eligible)

    def collate(
        self,
        padding_side: str,
        mask_probability: float,
        seed: int,
        **kwargs: float,
    ) -> dict[str, torch.Tensor]:
        """Collate ``examples`` with a seeded ``MNTPCollator``."""
        collator = MNTPCollator(
            self.tokenizers[padding_side],
            mask_probability=mask_probability,
            **kwargs,
        )
        torch.manual_seed(seed)

        return collator(self.examples)

    def test_first_position_and_padding_never_labelled(self) -> None:
        """Padding and each row's first real token are never targets."""
        for padding_side in ("right", "left"):
            for seed in SEEDS:
                with self.subTest(padding_side=padding_side, seed=seed):
                    batch = self.collate(padding_side, 1.0, seed)
                    labelled = batch["labels"].ne(-100)
                    valid = batch["attention_mask"].bool()

                    self.assertFalse(labelled[:, 0].any())
                    self.assertFalse((labelled & ~valid).any())

                    first_valid = valid.int().argmax(dim=1)
                    rows = torch.arange(valid.size(0))
                    self.assertFalse(labelled[rows, first_valid].any())

    def test_special_tokens_never_selected(self) -> None:
        """No label is a special token id."""
        special = torch.tensor(sorted(self.special_ids))

        for padding_side in ("right", "left"):
            for seed in SEEDS:
                with self.subTest(padding_side=padding_side, seed=seed):
                    batch = self.collate(padding_side, 1.0, seed)
                    labels = batch["labels"]
                    targets = labels[labels.ne(-100)]

                    self.assertGreater(targets.numel(), 0)
                    self.assertFalse(torch.isin(targets, special).any())

    def test_every_row_with_eligible_tokens_gets_a_target(self) -> None:
        """Rows with eligible tokens get a target, others get none."""
        expected = torch.tensor(self.has_eligible)

        for padding_side in ("right", "left"):
            for mask_probability in (1e-6, 0.2):
                for seed in SEEDS:
                    with self.subTest(
                        padding_side=padding_side,
                        mask_probability=mask_probability,
                        seed=seed,
                    ):
                        batch = self.collate(padding_side, mask_probability, seed)
                        has_target = batch["labels"].ne(-100).any(dim=1)

                        self.assertTrue(torch.equal(has_target, expected))

    def test_corruption_only_touches_selected_tokens(self) -> None:
        """Targets become the mask token; all others stay unchanged."""
        tokenizer = self.tokenizers["right"]
        padded = tokenizer.pad(self.examples, padding=True, return_tensors="pt")
        original = padded["input_ids"]

        for seed in SEEDS:
            with self.subTest(seed=seed):
                batch = self.collate(
                    "right",
                    0.5,
                    seed,
                    mask_replace_probability=1.0,
                    random_replace_probability=0.0,
                )
                labelled = batch["labels"].ne(-100)
                input_ids = batch["input_ids"]

                self.assertTrue(labelled.any())
                self.assertTrue(
                    torch.equal(batch["labels"][labelled], original[labelled])
                )
                self.assertTrue(input_ids[labelled].eq(tokenizer.mask_token_id).all())
                self.assertTrue(torch.equal(input_ids[~labelled], original[~labelled]))


class TestMNTP(unittest.TestCase):
    """Tokenization and packing of the MNTP training data."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build an ``MNTP`` trainer without loading a model."""
        super().setUpClass()
        cls.tokenizer = load_mntp_tokenizer("right")
        cls.mntp = MNTP(
            model=None,  # type: ignore[arg-type]
            tokenizer=cls.tokenizer,
            collator=MNTPCollator(cls.tokenizer),
            seq_length=4,
            training_args=TrainingArguments(report_to="none"),
            training_data=Dataset.from_dict({"text": []}),
            mntp_config=MNTPConfig(),
        )

    def test_prepare_dataset_drops_other_columns(self) -> None:
        """Only packed ``input_ids`` and ``attention_mask`` remain."""
        dataset = Dataset.from_dict(
            {"text": ["first document", "second one is longer"], "id": [0, 1]}
        )

        packed = self.mntp._prepare_dataset(dataset)

        self.assertEqual(set(packed.column_names), {"input_ids", "attention_mask"})
        self.assertGreater(len(packed), 0)
        for ids in packed["input_ids"]:
            self.assertEqual(len(ids), 4)

    def test_tokenize_appends_eos(self) -> None:
        """Every document is terminated with the EOS token."""
        texts = ["first document", "second one"]

        encoded = self.mntp._tokenize({"text": texts}, self.tokenizer)

        self.assertEqual(len(encoded["input_ids"]), len(texts))
        for text, ids in zip(texts, encoded["input_ids"], strict=True):
            plain = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            self.assertEqual(ids, [*plain, self.tokenizer.eos_token_id])

    def test_pack_makes_fixed_length_chunks(self) -> None:
        """Documents are concatenated; the partial tail is dropped."""
        batch = {"input_ids": [[0, 1, 2], [3, 4, 5, 6, 7], [8, 9]]}

        packed = self.mntp._pack(batch)

        self.assertEqual(packed["input_ids"], [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(packed["attention_mask"], [[1] * 4] * 2)


if __name__ == "__main__":
    unittest.main()
