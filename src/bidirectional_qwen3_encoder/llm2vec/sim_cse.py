"""Unsupervised SimCSE training for LLM2Vec.

SimCSE is the third step of the LLM2Vec decoder-to-encoder conversion.
Each sentence is used as its own positive pair, and attention dropout
yields two different views of it. Other sentences in the batch serve
as negatives in a contrastive loss
(``CachedMultipleNegativesRankingLoss``).

``SimCSE`` loads a SentenceTransformer, e.g. the output of
``SentenceTransformerConverter``, builds anchor-positive pairs from a
text dataset, trains with the ``SentenceTransformerTrainer`` and saves
the trained model.

Embedding quality is tracked with an
``EmbeddingSimilarityEvaluator`` on an STS dataset (STS-B by default).

Examples:
    Train a converted SentenceTransformer with SimCSE::

        from sentence_transformers import (
            SentenceTransformerTrainingArguments,
        )

        from bidirectional_qwen3_encoder.llm2vec.settings import (
            SimCSELossConfig,
            TextDatasetConfig,
        )
        from bidirectional_qwen3_encoder.llm2vec.sim_cse import SimCSE

        simcse = SimCSE(
            name="qwen3-0.6b-simcse",
            model_id="models/qwen3-0.6b-st",
            loss_config=SimCSELossConfig(),
            dataset_config=TextDatasetConfig(
                dataset_id="Salesforce/wikitext",
                dataset_config_name="wikitext-103-raw-v1",
            ),
            training_args=SentenceTransformerTrainingArguments(),
        )
        simcse.train()  # saves to ./models/qwen3-0.6b-simcse
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict, load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import (
    EmbeddingSimilarityEvaluator,
)
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
)
from transformers.trainer_callback import PrinterCallback, ProgressCallback

from bidirectional_qwen3_encoder.llm2vec.settings import (
    SimCSELossConfig,
    STSEvalConfig,
    TextDatasetConfig,
)
from bidirectional_qwen3_encoder.utils.callbacks import QuietProgressCallback
from bidirectional_qwen3_encoder.utils.serialize import _to_serializable
from bidirectional_qwen3_encoder.utils.training_logger import (
    STSTrainingRecord,
    TrainingLogger,
    TrainingRecord,
)
from bidirectional_qwen3_encoder.utils.types import AttentionImplementations

_DEFAULT_STS_EVAL_CONFIG = STSEvalConfig()
_STS_EVALUATOR_NAME = "sts"


class SimCSE:
    """Unsupervised SimCSE training of a SentenceTransformer.

    ``model_id`` must point to a SentenceTransformer, e.g. the output of
    ``SentenceTransformerConverter``.
    """

    def __init__(
        self,
        name: str,
        model_id: str,
        loss_config: SimCSELossConfig,
        dataset_config: TextDatasetConfig,
        training_args: SentenceTransformerTrainingArguments,
        sts_eval_config: STSEvalConfig | None = _DEFAULT_STS_EVAL_CONFIG,
        min_text_length: int = 32,
        attn_implementation: AttentionImplementations | None = None,
        max_seq_length: int | None = None,
        attention_dropout: float = 0.3,
        out_dir: Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self._name = name
        self._model_id = model_id
        self._attn_implementation = attn_implementation
        self._max_seq_length = max_seq_length
        self._attention_dropout = attention_dropout
        self._training_args = training_args
        self._training_args.run_name = self._name
        self._loss_config = loss_config
        self._dataset_config = dataset_config
        self._sts_eval_config = sts_eval_config
        self._min_text_length = min_text_length
        self._out_dir = (
            out_dir if out_dir else Path.joinpath(Path.cwd(), "models", f"{self._name}")
        )
        self._training_args.output_dir = str(self._out_dir)
        self._dtype = dtype

    def _load_dataset(self) -> DatasetDict:
        """Loads a text dataset as anchor-positive pairs.

        Drops texts shorter than ``min_text_length`` characters, such
        as empty lines and headings. Every text becomes its own
        positive.

        Returns:
            DatasetDict: Dataset with "anchor" and "positive" columns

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

        column = self._dataset_config.sentences_column
        ds = ds.filter(
            lambda batch: [
                len(text.strip()) >= self._min_text_length for text in batch[column]
            ],
            batched=True,
        )
        ds = ds.map(
            lambda batch: {
                "anchor": [text.strip() for text in batch[column]],
                "positive": [text.strip() for text in batch[column]],
            },
            batched=True,
            remove_columns=next(iter(ds.column_names.values())),
        )

        return ds

    def _build_evaluator(self) -> EmbeddingSimilarityEvaluator | None:
        """Builds an STS evaluator from ``sts_eval_config``.

        Returns:
            EmbeddingSimilarityEvaluator | None: Evaluator, or None if
                STS evaluation is disabled
        """
        config = self._sts_eval_config
        if config is None:
            return None

        sts = load_dataset(
            config.dataset_id,
            name=config.dataset_config_name,
            split=config.split,
        )

        return EmbeddingSimilarityEvaluator(
            sentences1=sts[config.sentence1_column],
            sentences2=sts[config.sentence2_column],
            scores=sts[config.score_column],
            batch_size=self._training_args.per_device_eval_batch_size,
            name=_STS_EVALUATOR_NAME,
        )

    def train(self) -> None:
        """Train a ``BidirectionalQwen3Model`` model with SimCSE."""
        model_kwargs: dict = {"dtype": self._dtype}
        if self._attn_implementation is not None:
            model_kwargs["attn_implementation"] = self._attn_implementation.value
        model = SentenceTransformer(
            self._model_id,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
            config_kwargs={"attention_dropout": self._attention_dropout},
        )
        if self._max_seq_length is not None:
            model.max_seq_length = self._max_seq_length

        ds = self._load_dataset()

        trainer = SentenceTransformerTrainer(
            model=model,
            args=self._training_args,
            train_dataset=ds[self._dataset_config.train_key],
            eval_dataset=(
                ds[self._dataset_config.eval_key]
                if self._dataset_config.eval_key
                else None
            ),
            loss=CachedMultipleNegativesRankingLoss(
                model=model, **asdict(self._loss_config)
            ),
            evaluator=self._build_evaluator(),
        )

        trainer.remove_callback(ProgressCallback)
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(QuietProgressCallback)

        trainer.train()

        record_cls = (
            STSTrainingRecord if self._sts_eval_config is not None else TrainingRecord
        )
        training_logger = TrainingLogger(log_path=self._out_dir, record_cls=record_cls)
        training_logger(trainer.state.log_history)

        trainer.save_model(str(self._out_dir))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the trainer config to a dict.

        Returns:
            dict[str, Any]: Serialized config dict
        """
        return {
            name.lstrip("_"): _to_serializable(value)
            for name, value in vars(self).items()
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
