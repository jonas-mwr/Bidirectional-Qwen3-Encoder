"""Masked next token prediction (MNTP) training for LLM2Vec.

MNTP is the second step of the LLM2Vec decoder-to-encoder conversion.
After enabling bidirectional attention, the model learns to use future
context by predicting masked tokens. As in next token prediction, the
token at position ``i`` is predicted from the output at position
``i - 1``.

``MNTPCollator`` pads batches, selects tokens for prediction and
corrupts them with the mask token or random tokens.

``MNTP`` loads a Qwen3 checkpoint as ``BidirectionalQwen3ModelForMNTP``,
packs a text dataset into fixed-length chunks, trains with the HF
``Trainer`` and saves the encoder backbone and tokenizer.

Examples:
    Train an encoder backbone with MNTP::

        from bidirectional_qwen3_encoder.llm2vec.mntp import MNTP
        from bidirectional_qwen3_encoder.llm2vec.settings import (
            MNTPConfig,
            MNTPTrainingArguments,
            TextDatasetConfig,
        )
        from bidirectional_qwen3_encoder.utils.types import (
            AttentionImplementations,
        )

        mntp = MNTP(
            name="qwen3-0.6b-mntp",
            model_id="Qwen/Qwen3-0.6B",
            attn_implementation=AttentionImplementations.SDPA,
            max_seq_length=512,
            dataset_config=TextDatasetConfig(
                dataset_id="Salesforce/wikitext",
                dataset_config_name="wikitext-103-raw-v1",
            ),
            training_args=MNTPTrainingArguments(),
            mntp_config=MNTPConfig(),
        )
        mntp.train()  # saves to ./models/qwen3-0.6b-mntp
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoTokenizer,
    BatchEncoding,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)
from transformers.tokenization_utils_base import EncodedInput
from transformers.trainer_callback import PrinterCallback, ProgressCallback

from bidirectional_qwen3_encoder.llm2vec.settings import (
    MNTPConfig,
    TextDatasetConfig,
)
from bidirectional_qwen3_encoder.model.bidirectional_qwen3 import (
    BidirectionalQwen3ModelForMNTP,
)
from bidirectional_qwen3_encoder.utils.callbacks import QuietProgressCallback
from bidirectional_qwen3_encoder.utils.serialize import _to_serializable
from bidirectional_qwen3_encoder.utils.training_logger import (
    TrainingLogger,
)
from bidirectional_qwen3_encoder.utils.types import AttentionImplementations


@dataclass
class MNTPCollator:
    """Data collator for MNTP training.

    Returns tokenized corrupted input for MNTP training on an LM head.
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
                input_ids, attention_mask and label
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
        """Retrieves special tokens from a tokenizer.

        Args:
            original (torch.Tensor): Tensor of input tokens

        Returns:
            torch.Tensor: Tensor of special tokens
        """
        return torch.isin(original, self._special_ids)

    def _get_labels(
        self, original: torch.Tensor, selected: torch.Tensor
    ) -> torch.Tensor:
        """Retrieves masked labels for MNTP.

        Args:
            original (torch.Tensor): Tensor of input tokens
            selected (torch.Tensor): Boolean mask of selected tokens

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
            original (torch.Tensor): Tensor of input tokens
            selected (torch.Tensor): Boolean mask of selected tokens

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
    """MNTP Trainer."""

    def __init__(
        self,
        name: str,
        model_id: str,
        attn_implementation: AttentionImplementations,
        max_seq_length: int,
        dataset_config: TextDatasetConfig,
        training_args: TrainingArguments,
        mntp_config: MNTPConfig,
        out_dir: Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self._name = name
        self._model_id = model_id
        self._attn_implementation = attn_implementation
        self._max_seq_length = max_seq_length
        self._training_args = training_args
        self._training_args.run_name = self._name
        self._mntp_config = mntp_config
        self._dataset_config = dataset_config
        self._out_dir = (
            out_dir if out_dir else Path.joinpath(Path.cwd(), "models", f"{self._name}")
        )
        self._training_args.output_dir = str(self._out_dir)
        self._dtype = dtype
        self._training_logger = TrainingLogger(log_path=self._out_dir)

    def _tokenize(
        self, batch: dict[str, list[str]], tokenizer: PreTrainedTokenizerBase
    ) -> dict[str, list[list[int]]]:
        """Tokenizes a batch and terminates each document with EOS.

        The EOS token marks document boundaries after packing.

        Args:
            batch (dict[str, list[str]]): Batch of examples
            tokenizer (PreTrainedTokenizerBase): Tokenizer

        Returns:
            dict[str, list[list[int]]]: Batch with "input_ids" only

        Raises:
            TypeError: If the tokenizer has no EOS token
        """
        eos_token_id = tokenizer.eos_token_id
        if not isinstance(eos_token_id, int):
            raise TypeError("Tokenizer has no EOS token.")

        encoded = tokenizer(
            batch[self._dataset_config.sentences_column], add_special_tokens=False
        )

        return {"input_ids": [ids + [eos_token_id] for ids in encoded["input_ids"]]}

    def _pack(self, batch: dict[str, list[list[int]]]) -> dict:
        """Concatenates documents into equal-sized chunks w/o padding.

        Trailing tokens that do not fill a complete chunk are dropped.
        Packs batch with "input_ids" chunks of exactly max_seq_length
        tokens and an all-ones "attention_mask" of the same shape.

        Args:
            batch (dict[str, list[list[int]]]): Tokenized batch

        Returns:
            dict: Packed batch
        """
        ids = [t for seq in batch["input_ids"] for t in seq]
        n = len(ids) // self._max_seq_length * self._max_seq_length
        chunks = [
            ids[i : i + self._max_seq_length] for i in range(0, n, self._max_seq_length)
        ]

        return {
            "input_ids": chunks,
            "attention_mask": [[1] * self._max_seq_length for _ in chunks],
        }

    def _load_dataset(
        self,
        tokenizer: PreTrainedTokenizerBase,
    ) -> DatasetDict:
        """Loads a text dataset.

        Tokenizes and packs dataset into fixed-length chunks for MNTP.

        Args:
            tokenizer (PreTrainedTokenizerBase): Tokenizer

        Returns:
            DatasetDict: Dataset

        Raises:
            KeyError: If a configured split is missing from the dataset
        """
        ds = load_dataset(
            self._dataset_config.dataset_id,
            name=self._dataset_config.dataset_config_name,
        )

        required = [self._dataset_config.train_key]
        if self._dataset_config.eval_key:
            required.append(self._dataset_config.eval_key)
        for split in required:
            if split not in ds:
                raise KeyError(
                    f"Split {split!r} not in dataset. Available: {list(ds)}."
                )

        ds = ds.map(
            self._tokenize,
            batched=True,
            remove_columns=next(iter(ds.column_names.values())),
            fn_kwargs={"tokenizer": tokenizer},
        )
        ds = ds.map(
            self._pack,
            batched=True,
            remove_columns=["input_ids"],
        )

        return ds

    def train(self) -> None:
        """Train a ``BidirectionalQwen3Model`` model with MNTP."""
        model = BidirectionalQwen3ModelForMNTP.from_pretrained(
            self._model_id,
            dtype=self._dtype,
            attn_implementation=self._attn_implementation,
        )

        tokenizer = AutoTokenizer.from_pretrained(self._model_id, padding_side="right")
        if self._mntp_config.mask_token:
            tokenizer.mask_token = self._mntp_config.mask_token

        ds = self._load_dataset(tokenizer)

        trainer = Trainer(
            model=model,
            args=self._training_args,
            train_dataset=ds[self._dataset_config.train_key],
            eval_dataset=(
                ds[self._dataset_config.eval_key]
                if self._dataset_config.eval_key
                else None
            ),
            data_collator=MNTPCollator(
                tokenizer,
                self._mntp_config.mask_probability,
                self._mntp_config.mask_replace_probability,
                self._mntp_config.random_replace_probability,
            ),
            processing_class=tokenizer,
        )

        trainer.remove_callback(ProgressCallback)
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(QuietProgressCallback)

        trainer.train()

        self._training_logger(trainer.state.log_history)

        model.model.save_pretrained(f"{self._out_dir}")
        tokenizer.save_pretrained(f"{self._out_dir}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the trainer config to a dict.

        Returns:
            dict[str, Any]: Serialized config dict
        """
        return {
            name.lstrip("_"): _to_serializable(value)
            for name, value in vars(self).items()
            if name != "_training_logger"
        }

    def to_json(self, path: Path | None = None, indent: int = 2) -> str:
        """Serialize the trainer config to json.

        Args:
            path (Path | None, optional): Save path. Defaults to None.
            indent (int, optional): JSON indentation. Defaults to 2.

        Returns:
            str: JSON string
        """
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            path.write_text(text)

        return text
