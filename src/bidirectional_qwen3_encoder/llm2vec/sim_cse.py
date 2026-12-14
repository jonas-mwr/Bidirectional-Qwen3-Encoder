"""Unsupervised SimCSE training for LLM2Vec.

SimCSE is the third step of the LLM2Vec decoder-to-encoder conversion.
Each sentence is used as its own positive pair, and attention dropout
yields two different views of it. Other sentences in the batch serve
as negatives in a contrastive loss
(``CachedMultipleNegativesRankingLoss``).

``SimCSE`` takes a SentenceTransformer, e.g. the output of
``SentenceTransformerConverter`` loaded with attention dropout, turns
training and (optional) evaluation datasets with a ``"text"`` column
into anchor-positive pairs, trains with the
``SentenceTransformerTrainer`` and, if ``out_dir`` is set, saves the
model and training log there.

Embedding quality can be tracked with an
``EmbeddingSimilarityEvaluator`` on an STS dataset. Name it
``STS_EVALUATOR_NAME`` so that its score shows up in the training log.

Examples:
    Train a converted SentenceTransformer with SimCSE::

        from pathlib import Path

        from datasets import load_dataset
        from sentence_transformers import (
            SentenceTransformer,
            SentenceTransformerTrainingArguments,
        )
        from sentence_transformers.sentence_transformer import (
            evaluation,
            losses,
        )

        from bidirectional_qwen3_encoder import (
            STS_EVALUATOR_NAME,
            SimCSE,
        )

        model = SentenceTransformer(
            "models/ST-MNTP-Qwen3-0.6B",
            trust_remote_code=True,
            config_kwargs={"attention_dropout": 0.3},
        )
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        sts = load_dataset(
            "sentence-transformers/stsb", split="validation"
        )

        simcse = SimCSE(
            model=model,
            loss=losses.CachedMultipleNegativesRankingLoss(model),
            training_args=SentenceTransformerTrainingArguments(
                max_steps=1000
            ),
            training_data=ds["train"],
            eval_data=ds["validation"],
            evaluator=evaluation.EmbeddingSimilarityEvaluator(
                sts["sentence1"],
                sts["sentence2"],
                sts["score"],
                name=STS_EVALUATOR_NAME,
            ),
            out_dir=Path("models/SimCSE-Qwen3-0.6B"),
        )
        simcse.train()
"""

import copy
from pathlib import Path

from datasets import Dataset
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

from bidirectional_qwen3_encoder._utils.callbacks import QuietProgressCallback
from bidirectional_qwen3_encoder._utils.training_logger import (
    STSTrainingRecord,
    TrainingLogger,
    TrainingRecord,
)

STS_EVALUATOR_NAME = "sts"


class SimCSE:
    """Unsupervised SimCSE trainer.

    Args:
        model: SentenceTransformer to train, loaded with attention
            dropout
        loss: Contrastive loss over in-batch negatives
        training_args: Training arguments. Not modified; a copy with
            ``output_dir=out_dir`` is used if ``out_dir`` is set
        training_data: Dataset with a ``"text"`` column
        eval_data: Optional evaluation dataset with a ``"text"`` column
        evaluator: Optional STS evaluator. Name it
            ``STS_EVALUATOR_NAME`` to log its score
        min_text_length: Texts shorter than this many characters after
            stripping are dropped
        out_dir: If set, the model and the training log are saved
            there after training
    """

    def __init__(
        self,
        model: SentenceTransformer,
        loss: CachedMultipleNegativesRankingLoss,
        training_args: SentenceTransformerTrainingArguments,
        training_data: Dataset,
        eval_data: Dataset | None = None,
        evaluator: EmbeddingSimilarityEvaluator | None = None,
        min_text_length: int = 32,
        out_dir: Path | None = None,
    ) -> None:
        self.model = model
        self.loss = loss
        self.training_args = training_args
        self.training_data = training_data
        self.eval_data = eval_data
        self.evaluator = evaluator
        self.min_text_length = min_text_length
        self.out_dir = out_dir
        if self.out_dir is not None:
            self.training_args = copy.copy(training_args)
            self.training_args.output_dir = str(self.out_dir)

    def _prepare_dataset(self, dataset: Dataset) -> Dataset:
        """Turns a text dataset into anchor-positive pairs.

        Drops texts shorter than ``min_text_length`` characters after
        stripping, such as empty lines and headings. Every text becomes
        its own positive.

        Args:
            dataset: Dataset with a ``"text"`` column

        Returns:
            Dataset: Stripped texts in ``"anchor"`` and ``"positive"``
        """
        ds = dataset.filter(
            lambda batch: [
                len(text.strip()) >= self.min_text_length for text in batch["text"]
            ],
            batched=True,
        )

        return ds.map(
            lambda batch: {
                "anchor": [text.strip() for text in batch["text"]],
                "positive": [text.strip() for text in batch["text"]],
            },
            batched=True,
            remove_columns=ds.column_names,
        )

    def train(self) -> None:
        """Trains a SentenceTransformer with SimCSE."""
        trainer = SentenceTransformerTrainer(
            model=self.model,
            args=self.training_args,
            train_dataset=self._prepare_dataset(self.training_data),
            eval_dataset=(
                self._prepare_dataset(self.eval_data)
                if self.eval_data is not None
                else None
            ),
            loss=self.loss,
            evaluator=self.evaluator,
        )

        trainer.remove_callback(ProgressCallback)
        trainer.remove_callback(PrinterCallback)
        trainer.add_callback(QuietProgressCallback)

        trainer.train()

        if self.out_dir:
            trainer.save_model(str(self.out_dir))
            record_cls = (
                STSTrainingRecord if self.evaluator is not None else TrainingRecord
            )
            training_logger = TrainingLogger(
                log_path=self.out_dir, record_cls=record_cls
            )
            training_logger(trainer.state.log_history)
