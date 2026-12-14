"""Train a SentenceTransformer with unsupervised SimCSE.

Example:
    python scripts/sim_cse.py -m models/ST-MNTP-Qwen3-0.6B -a sdpa
        -l 512 -d Salesforce/wikitext
        --dataset_name wikitext-103-raw-v1 --eval_key validation
"""

import argparse
from pathlib import Path
from typing import Literal

import torch
from datasets import load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import (
    EmbeddingSimilarityEvaluator,
)
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
)

from bidirectional_qwen3_encoder.llm2vec.sim_cse import (
    STS_EVALUATOR_NAME,
    SimCSE,
)

LOGGING_STRATEGY = "steps"
LOGGING_STEPS_RATIO = 0.1
LOGGING_FIRST_STEP = True
EVAL_STRATEGY = "steps"
EVAL_STEPS_RATIO = 0.1
EVAL_ON_START = True
SAVE_STRATEGY = "no"
SEED = 42
DATA_SEED = 42

DIRECTIONS = ("query_to_doc", "doc_to_query")
PARTITION_MODE = "joint"
HARDNESS_MODE = "in_batch_negatives"
HARDNESS_STRENGTH = 9.0

STS_SENTENCE1_COLUMN = "sentence1"
STS_SENTENCE2_COLUMN = "sentence2"
STS_SCORE_COLUMN = "score"


def run_sim_cse(
    model_id: str,
    dataset_id: str,
    attention: Literal["eager", "sdpa", "flash_attention_2"] | None = None,
    seq_length: int | None = None,
    dataset_name: str | None = None,
    eval_key: str | None = None,
    attention_dropout: float = 0.3,
    min_text_length: int = 32,
    steps: int = 1000,
    batch_size: int = 128,
    lr: float = 3e-5,
    lr_scheduler: str = "cosine",
    warmup_ratio: float = 0.1,
    optimizer: str = "stable_adamw",
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 0.0,
    scale: float = 20.0,
    mini_batch_size: int = 32,
    sts: bool = True,
    sts_dataset_id: str = "sentence-transformers/stsb",
    sts_split: str = "validation",
    out_dir: Path | None = None,
    dtype: str = "bfloat16",
) -> None:
    """Trains a SentenceTransformer with unsupervised SimCSE.

    Loads the model with attention dropout, the dataset and the STS
    evaluator, then trains with fixed logging, evaluation, seed and loss
    settings (see the module constants). Logging and evaluation run
    every 10% of ``steps``. No checkpoints are saved during training.

    Args:
        model_id: HuggingFace ID or path to a SentenceTransformer, e.g.
            a ``to_st`` output
        dataset_id: HuggingFace ID or path to the dataset. Must have a
            ``"train"`` split with a ``"text"`` column
        attention: Attention implementation. Model default if None
        seq_length: Maximum sequence length. Model default if None
        dataset_name: Dataset config name
        eval_key: Dataset split used for the evaluation loss. No
            evaluation loss if None
        attention_dropout: Dropout rate in the attention layers. Must
            be >0 for SimCSE
        min_text_length: Minimum length in characters for a text to be
            used
        steps: Number of optimizer steps
        batch_size: Per-device training and STS evaluation batch size
        lr: Peak learning rate
        lr_scheduler: Learning rate scheduler type
        warmup_ratio: Fraction of ``steps`` used for warmup
        optimizer: Optimizer name, as accepted by
            ``TrainingArguments.optim``
        gradient_accumulation_steps: Steps to accumulate gradients over
        max_grad_norm: Max gradient norm for clipping. 0 disables
            clipping
        scale: Similarity scale of the contrastive loss
        mini_batch_size: Mini-batch size of the cached loss
        sts: Whether to evaluate on an STS dataset
        sts_dataset_id: HuggingFace ID or path to the STS dataset
        sts_split: Split of the STS dataset used for evaluation
        out_dir: Output directory for the model and stats. Defaults to
            ``./models/SimCSE-<name>``, where ``<name>`` is the part of
            ``model_id`` after the last ``/``
        dtype: Name of the torch dtype the model is loaded in

    Raises:
        TypeError: If ``dtype`` is not a torch dtype
    """
    torch_dtype = getattr(torch, dtype, None)
    if not isinstance(torch_dtype, torch.dtype):
        raise TypeError(f"Unknown torch dtype {dtype!r}.")

    if not out_dir:
        model_name = model_id.rstrip("/").rsplit("/", 1)[-1]
        out_dir = Path.joinpath(Path.cwd(), "models", f"SimCSE-{model_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(path=dataset_id, name=dataset_name)

    model_kwargs: dict = {"dtype": torch_dtype}
    if attention is not None:
        model_kwargs["attn_implementation"] = attention
    model = SentenceTransformer(
        model_id,
        trust_remote_code=True,
        model_kwargs=model_kwargs,
        config_kwargs={"attention_dropout": attention_dropout},
    )
    if seq_length is not None:
        model.max_seq_length = seq_length

    loss = CachedMultipleNegativesRankingLoss(
        model=model,
        scale=scale,
        mini_batch_size=mini_batch_size,
        directions=DIRECTIONS,
        partition_mode=PARTITION_MODE,
        hardness_mode=HARDNESS_MODE,
        hardness_strength=HARDNESS_STRENGTH,
    )

    evaluator = None
    if sts:
        sts_data = load_dataset(sts_dataset_id, split=sts_split)
        evaluator = EmbeddingSimilarityEvaluator(
            sentences1=sts_data[STS_SENTENCE1_COLUMN],
            sentences2=sts_data[STS_SENTENCE2_COLUMN],
            scores=sts_data[STS_SCORE_COLUMN],
            batch_size=batch_size,
            name=STS_EVALUATOR_NAME,
        )

    evaluates = evaluator is not None or eval_key is not None

    trainer = SimCSE(
        model=model,
        loss=loss,
        training_args=SentenceTransformerTrainingArguments(
            output_dir=str(out_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=0,
            max_steps=steps,
            learning_rate=lr,
            lr_scheduler_type=lr_scheduler,
            warmup_steps=int(warmup_ratio * steps),
            optim=optimizer,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_grad_norm=max_grad_norm,
            bf16=True,
            logging_strategy=LOGGING_STRATEGY,
            logging_steps=max(1, int(LOGGING_STEPS_RATIO * steps)),
            logging_first_step=LOGGING_FIRST_STEP,
            eval_strategy=EVAL_STRATEGY if evaluates else "no",
            eval_steps=max(1, int(EVAL_STEPS_RATIO * steps)),
            eval_on_start=EVAL_ON_START and evaluates,
            save_strategy=SAVE_STRATEGY,
            seed=SEED,
            data_seed=DATA_SEED,
        ),
        training_data=dataset["train"],
        eval_data=dataset[eval_key] if eval_key is not None else None,
        evaluator=evaluator,
        min_text_length=min_text_length,
        out_dir=out_dir,
    )

    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a SentenceTransformer with unsupervised SimCSE."
    )

    parser.add_argument(
        "-m",
        "--model_id",
        type=str,
        required=True,
        help="HuggingFace ID or path to a SentenceTransformer.",
    )
    parser.add_argument(
        "-d",
        "--dataset_id",
        type=str,
        required=True,
        help="HuggingFace ID or path to the dataset.",
    )
    parser.add_argument(
        "-a",
        "--attention",
        type=str,
        choices=["eager", "sdpa", "flash_attention_2"],
        default=None,
        help="Attention implementation. Model default if omitted.",
    )
    parser.add_argument(
        "-l",
        "--seq_length",
        type=int,
        default=None,
        help="Maximum sequence length. Model default if omitted.",
    )
    parser.add_argument(
        "--dataset_name", type=str, default=None, help="Dataset config name."
    )
    parser.add_argument(
        "--eval_key",
        type=str,
        default=None,
        help="Dataset split for the evaluation loss. None if omitted.",
    )
    parser.add_argument(
        "--attention_dropout",
        type=float,
        default=0.3,
        help="Dropout rate in the attention layers. Must be >0.",
    )
    parser.add_argument(
        "--min_text_length",
        type=int,
        default=32,
        help="Minimum text length in characters.",
    )
    parser.add_argument(
        "--steps", type=int, default=1000, help="Number of training steps."
    )
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Per-device batch size."
    )
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate.")
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        help="Learning rate scheduler type.",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Fraction of steps used for warmup.",
    )
    parser.add_argument(
        "--optimizer", type=str, default="stable_adamw", help="Optimizer."
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=0.0,
        help="Max gradient norm for clipping (0 disables).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=20.0,
        help="Similarity scale of the contrastive loss.",
    )
    parser.add_argument(
        "--mini_batch_size",
        type=int,
        default=32,
        help="Mini-batch size of the cached loss.",
    )
    parser.add_argument(
        "--no_sts",
        dest="sts",
        action="store_false",
        help="Do not evaluate on an STS dataset.",
    )
    parser.add_argument(
        "--sts_dataset_id",
        type=str,
        default="sentence-transformers/stsb",
        help="HuggingFace ID or path to the STS dataset.",
    )
    parser.add_argument(
        "--sts_split",
        type=str,
        default="validation",
        help="STS split used for evaluation.",
    )
    parser.add_argument(
        "-o",
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory, where model and stats are saved.",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Model dtype.")

    args = parser.parse_args()
    run_sim_cse(**vars(args))
