"""Masked next token prediction (MNTP) training for LLM2Vec.

MNTP is the second step of the LLM2Vec decoder-to-encoder conversion.
After enabling bidirectional attention, the model learns to use future
context by predicting masked tokens. As in next token prediction, the
token at position ``i`` is predicted from the output at position
``i - 1``.

``MNTPCollator`` pads batches, selects tokens for prediction and
corrupts them with the mask token or random tokens. The tokenizer needs
a mask token and a padding token.

``MNTP`` takes a ``BidirectionalQwen3ModelForMNTP``, packs training and
(optional) evaluation datasets with a ``"text"`` column into
fixed-length chunks, trains with the HF ``Trainer`` and, if ``out_dir``
is set, saves the encoder backbone, tokenizer and training log there.

Examples:
    Train an encoder backbone with MNTP::

        from pathlib import Path

        from datasets import load_dataset
        from transformers import AutoTokenizer, TrainingArguments

        from bidirectional_qwen3_encoder import (
            MNTP,
            BidirectionalQwen3ModelForMNTP,
            MNTPCollator,
        )

        model = BidirectionalQwen3ModelForMNTP.from_pretrained(
            "Qwen/Qwen3-0.6B"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-0.6B", padding_side="right"
        )
        tokenizer.mask_token = "_"
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

        mntp = MNTP(
            model=model,
            tokenizer=tokenizer,
            collator=MNTPCollator(tokenizer),
            seq_length=512,
            training_args=TrainingArguments(max_steps=1000),
            training_data=ds["train"],
            eval_data=ds["validation"],
            out_dir=Path("models/qwen3-0.6b-mntp"),
        )
        mntp.train()
"""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import (
    BatchEncoding,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)
from transformers.tokenization_utils_base import EncodedInput
from transformers.trainer_callback import PrinterCallback, ProgressCallback

from bidirectional_qwen3_encoder._utils.callbacks import QuietProgressCallback
from bidirectional_qwen3_encoder._utils.training_logger import (
    TrainingLogger,
)
from bidirectional_qwen3_encoder.model.bidirectional_qwen3 import (
    BidirectionalQwen3ModelForMNTP,
)


@dataclass
class MNTPCollator:
    """Data collator for MNTP training.

    Returns tokenized corrupted input for MNTP training on an LM head.

    Args:
        tokenizer: Tokenizer with a mask token and a padding token
        mask_probability: Probability of selecting a token for
            prediction. Every row with eligible tokens gets at least
            one target
        mask_replace_probability: Probability of replacing a selected
            token with the mask token
        random_replace_probability: Probability of replacing a
            selected token with a random token. The rest stay unchanged

    Raises:
        TypeError: If the tokenizer has no mask token
        ValueError: If the tokenizer has no padding token or a
            probability is out of range
    """

    tokenizer: PreTrainedTokenizerBase
    mask_probability: float = 0.20
    mask_replace_probability: float = 0.80
    random_replace_probability: float = 0.10
    _mask_token_id: int = field(init=False, repr=False)
    _special_ids: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mask_token_id = self.tokenizer.mask_token_id
        if not isinstance(mask_token_id, int):
            raise TypeError("Configure a valid mask token first.")
        self._mask_token_id = mask_token_id
        if self.tokenizer.pad_token_id is None:
            raise ValueError("Configure a padding token first.")
        if not 0.0 < self.mask_probability <= 1.0:
            raise ValueError("mask_probability must be in (0, 1].")
        if not 0.0 <= self.mask_replace_probability <= 1.0:
            raise ValueError("mask_replace_probability must be in [0, 1].")
        if not 0.0 <= self.random_replace_probability <= 1.0:
            raise ValueError("random_replace_probability must be in [0, 1].")
        if (
            not 0.0
            < (self.mask_replace_probability + self.random_replace_probability)
            <= 1.0
        ):
            raise ValueError(
                "mask_replace_probability+random_replace_probability must be in (0, 1]."
            )

        self._special_ids = torch.tensor(
            self.tokenizer.all_special_ids, dtype=torch.long
        )

    def __call__(
        self,
        examples: BatchEncoding[Any]
        | list[BatchEncoding[Any]]
        | dict[str, EncodedInput]
        | dict[str, list[EncodedInput]]
        | list[dict[str, EncodedInput]],
    ) -> dict[str, torch.Tensor]:
        """Masks tokens for MNTP training.

        Args:
            examples: Encoded examples.
                Contains unpadded input_ids and attention_mask

        Returns:
            dict[str, torch.Tensor]: A dict containing the corrupted
                input_ids, attention_mask and labels
        """
        batch = self.tokenizer.pad(
            examples,
            padding=True,
            return_tensors="pt",
        )

        original: torch.Tensor = batch["input_ids"]
        valid: torch.Tensor = batch["attention_mask"].bool()

        special = self._get_special_tokens(original)

        eligible = valid & ~special

        eligible[:, 0] = False
        eligible[:, 1:] &= valid[:, :-1]

        selected = (torch.rand(original.shape) < self.mask_probability) & eligible

        for row in range(original.size(0)):
            if not selected[row].any():
                candidates = eligible[row].nonzero(as_tuple=True)[0]
                if candidates.numel():
                    index = int(torch.randint(candidates.numel(), (1,)).item())
                    selected[row, candidates[index]] = True

        labels = self._get_labels(original, selected)

        corrupted = self._corrupt_tokens(original, selected)

        return {
            "input_ids": corrupted,
            "attention_mask": batch["attention_mask"],
            "labels": labels,
        }

    def _get_special_tokens(self, original: torch.Tensor) -> torch.Tensor:
        """Marks the positions of the tokenizer's special tokens.

        Args:
            original: Tensor of input tokens

        Returns:
            torch.Tensor: Boolean mask, True at special tokens
        """
        return torch.isin(original, self._special_ids)

    def _get_labels(
        self, original: torch.Tensor, selected: torch.Tensor
    ) -> torch.Tensor:
        """Retrieves masked labels for MNTP.

        Args:
            original: Tensor of input tokens
            selected: Boolean mask of selected tokens

        Returns:
            torch.Tensor: Labels
        """
        labels = original.clone()
        labels[~selected] = -100

        return labels

    def _corrupt_tokens(
        self, original: torch.Tensor, selected: torch.Tensor
    ) -> torch.Tensor:
        """Corrupts tokens with configured probabilities for MNTP.

        Args:
            original: Tensor of input tokens
            selected: Boolean mask of selected tokens

        Returns:
            torch.Tensor: Tensor of corrupted input tokens
        """
        corrupted = original.clone()
        replacement_draw = torch.rand(original.shape)

        replace_with_mask = selected & (
            replacement_draw < self.mask_replace_probability
        )
        replace_with_random = (
            selected
            & (replacement_draw >= self.mask_replace_probability)
            & (
                replacement_draw
                < (self.mask_replace_probability + self.random_replace_probability)
            )
        )

        corrupted[replace_with_mask] = self._mask_token_id

        random_ids = torch.randint(
            self.tokenizer.vocab_size,
            original.shape,
            dtype=original.dtype,
        )
        corrupted[replace_with_random] = random_ids[replace_with_random]

        return corrupted


class MNTP:
    """MNTP trainer.

    Args:
        model: Model to train
        tokenizer: Tokenizer, saved to ``out_dir`` with the encoder
        collator: Collator that corrupts the packed sequences
        seq_length: Length of the packed training sequences
        training_args: Training arguments. Not modified; a copy with
            ``output_dir=out_dir`` is used if ``out_dir`` is set
        training_data: Dataset with a ``"text"`` column
        eval_data: Optional evaluation dataset with a ``"text"`` column
        out_dir: If set, the encoder backbone
            (``BidirectionalQwen3Model``), the tokenizer and the
            training log are saved there after training
    """

    def __init__(
        self,
        model: BidirectionalQwen3ModelForMNTP,
        tokenizer: PreTrainedTokenizerBase,
        collator: MNTPCollator,
        seq_length: int,
        training_args: TrainingArguments,
        training_data: Dataset,
        eval_data: Dataset | None = None,
        out_dir: Path | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.collator = collator
        self.seq_length = seq_length
        self.training_args = training_args
        self.training_data = training_data
        self.eval_data = eval_data
        self.out_dir = out_dir
        if self.out_dir is not None:
            self.training_args = copy.copy(training_args)
            self.training_args.output_dir = str(self.out_dir)

    def _tokenize(
        self, batch: dict[str, list[str]], tokenizer: PreTrainedTokenizerBase
    ) -> dict[str, list[list[int]]]:
        """Tokenizes a batch and terminates each document with EOS.

        The EOS token marks document boundaries after packing.

        Args:
            batch: Batch of examples
            tokenizer: Tokenizer

        Returns:
            dict[str, list[list[int]]]: Batch with "input_ids" only

        Raises:
            TypeError: If the tokenizer has no EOS token
        """
        eos_token_id = tokenizer.eos_token_id
        if not isinstance(eos_token_id, int):
            raise TypeError("Tokenizer has no EOS token.")

        encoded = tokenizer(batch["text"], add_special_tokens=False)

        return {"input_ids": [ids + [eos_token_id] for ids in encoded["input_ids"]]}

    def _pack(self, batch: dict[str, list[list[int]]]) -> dict:
        """Concatenates documents into equal-sized chunks w/o padding.

        Trailing tokens that do not fill a complete chunk are dropped.
        Packs batch with "input_ids" chunks of exactly seq_length
        tokens and an all-ones "attention_mask" of the same shape.

        Args:
            batch: Tokenized batch

        Returns:
            dict: Packed batch
        """
        ids = [t for seq in batch["input_ids"] for t in seq]
        n = len(ids) // self.seq_length * self.seq_length
        chunks = [ids[i : i + self.seq_length] for i in range(0, n, self.seq_length)]

        return {
            "input_ids": chunks,
            "attention_mask": [[1] * self.seq_length for _ in chunks],
        }

    def _prepare_dataset(self, dataset: Dataset) -> Dataset:
        """Tokenizes and packs a text dataset into fixed-length chunks.

        Args:
            dataset: Dataset with a ``"text"`` column

        Returns:
            Dataset: Packed ``input_ids`` and ``attention_mask``
        """
        ds = dataset.map(
            self._tokenize,
            batched=True,
            remove_columns=dataset.column_names,
            fn_kwargs={"tokenizer": self.tokenizer},
        )

        return ds.map(self._pack, batched=True, remove_columns=["input_ids"])

    def train(self) -> None:
        """Train a ``BidirectionalQwen3Model`` model with MNTP."""
        trainer = Trainer(
            model=self.model,
            args=self.training_args,
            train_dataset=self._prepare_dataset(self.training_data),
            eval_dataset=(
                self._prepare_dataset(self.eval_data)
                if self.eval_data is not None
                else None
            ),
            data_collator=self.collator,
        )

        trainer.remove_callback(ProgressCallback)
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(QuietProgressCallback)

        trainer.train()

        if self.out_dir:
            self.model.model.save_pretrained(f"{self.out_dir}")
            self.tokenizer.save_pretrained(f"{self.out_dir}")
            training_logger = TrainingLogger(log_path=self.out_dir)
            training_logger(trainer.state.log_history)
