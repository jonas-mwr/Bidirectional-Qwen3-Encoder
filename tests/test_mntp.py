"""Tests for the MNTP collator, data preparation and training."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from datasets import Dataset
from safetensors.torch import load_file
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    TrainingArguments,
)

from bidirectional_qwen3_encoder import (
    BidirectionalQwen3Model,
    BidirectionalQwen3ModelForMNTP,
)
from bidirectional_qwen3_encoder.llm2vec.mntp import MNTP, MNTPCollator
from tests.fixtures import load_tokenizer, save_tiny_qwen3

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

    def test_targets_are_only_eligible_tokens(self) -> None:
        """No target on padding, special ids or a row's first token."""
        special = torch.tensor(sorted(self.special_ids))

        for padding_side in ("right", "left"):
            for seed in SEEDS:
                with self.subTest(padding_side=padding_side, seed=seed):
                    batch = self.collate(padding_side, 1.0, seed)
                    labels = batch["labels"]
                    labelled = labels.ne(-100)
                    valid = batch["attention_mask"].bool()

                    self.assertFalse((labelled & ~valid).any())

                    first_valid = valid.int().argmax(dim=1)
                    rows = torch.arange(valid.size(0))
                    self.assertFalse(labelled[rows, first_valid].any())

                    targets = labels[labelled]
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
                self.assertTrue(input_ids[labelled].eq(tokenizer.mask_token_id).all())  # type: ignore
                self.assertTrue(torch.equal(input_ids[~labelled], original[~labelled]))


class TestMNTP(unittest.TestCase):
    """Data preparation and training of ``MNTP``."""

    def test_prepare_dataset_packs_documents(self) -> None:
        """EOS-terminated documents are packed into full chunks."""
        tokenizer = load_mntp_tokenizer("right")
        seq_length = 4
        texts = ["first document", "the second one is longer", "third"]
        mntp = MNTP(
            model=None,  # type: ignore[arg-type]
            tokenizer=tokenizer,
            collator=MNTPCollator(tokenizer),
            seq_length=seq_length,
            training_args=TrainingArguments(report_to="none"),
            training_data=Dataset.from_dict({"text": []}),
        )

        packed = mntp._prepare_dataset(
            Dataset.from_dict({"text": texts, "id": [0, 1, 2]})
        )

        stream = [
            token
            for text in texts
            for token in [
                *tokenizer(text, add_special_tokens=False)["input_ids"],
                tokenizer.eos_token_id,
            ]
        ]
        n_chunks = len(stream) // seq_length
        self.assertGreater(n_chunks, 0)
        self.assertNotEqual(len(stream) % seq_length, 0)

        self.assertEqual(set(packed.column_names), {"input_ids", "attention_mask"})
        self.assertEqual(
            packed["input_ids"],
            [
                stream[i : i + seq_length]
                for i in range(0, n_chunks * seq_length, seq_length)
            ],
        )
        self.assertEqual(packed["attention_mask"], [[1] * seq_length] * n_chunks)

    def test_train_saves_encoder(self) -> None:
        """Training saves the bidirectional backbone and tokenizer."""
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = save_tiny_qwen3(Path(tmp, "qwen3"))
            out_dir = Path(tmp, "mntp")
            tokenizer = load_mntp_tokenizer("right")

            MNTP(
                model=BidirectionalQwen3ModelForMNTP.from_pretrained(
                    checkpoint, attn_implementation="sdpa", dtype=torch.float32
                ),
                tokenizer=tokenizer,
                collator=MNTPCollator(tokenizer),
                seq_length=8,
                training_args=TrainingArguments(
                    max_steps=2,
                    per_device_train_batch_size=2,
                    report_to="none",
                    use_cpu=True,
                    save_strategy="no",
                    disable_tqdm=True,
                ),
                training_data=Dataset.from_dict({"text": TEXTS * 4}),
                out_dir=out_dir,
            ).train()

            config = json.loads(Path(out_dir, "config.json").read_text())
            self.assertEqual(config["architectures"], ["BidirectionalQwen3Model"])
            weights = load_file(Path(out_dir, "model.safetensors"))
            self.assertFalse(any("lm_head" in name for name in weights))

            encoder = AutoModel.from_pretrained(out_dir)
            self.assertIsInstance(encoder, BidirectionalQwen3Model)
            self.assertEqual(
                AutoTokenizer.from_pretrained(out_dir).mask_token, MASK_TOKEN
            )


if __name__ == "__main__":
    unittest.main()
