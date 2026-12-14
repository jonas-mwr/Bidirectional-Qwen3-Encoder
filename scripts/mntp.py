"""Train a bidirectional Qwen3 model with masked next token prediction.

Example:
    python scripts/mntp.py -m Qwen/Qwen3-0.6B -a sdpa -l 512
        -d wikitext --dataset_name wikitext-103-raw-v1
        --eval_key validation
"""

import argparse
from pathlib import Path
from typing import Literal

from datasets import load_dataset
from transformers import AutoTokenizer, TrainingArguments

from bidirectional_qwen3_encoder.llm2vec.mntp import MNTP, MNTPCollator
from bidirectional_qwen3_encoder.model.bidirectional_qwen3 import (
    BidirectionalQwen3ModelForMNTP,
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


def run_mntp(
    model_id: str,
    attention: Literal["eager", "sdpa", "flash_attention_2"],
    seq_length: int,
    dataset_id: str,
    steps: int = 1000,
    batch_size: int = 128,
    lr: float = 5e-5,
    lr_scheduler: str = "cosine",
    warmup_ratio: float = 0.1,
    optimizer: str = "stable_adamw",
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 0.0,
    eval_key: str | None = None,
    dataset_name: str | None = None,
    mask_token: str | None = "_",
    mask_probability: float = 0.2,
    mask_replace_probability: float = 0.8,
    random_replace_probability: float = 0.1,
    out_dir: Path | None = None,
    dtype: str = "bfloat16",
) -> None:
    """Trains a ``BidirectionalQwen3ModelForMNTP`` with MNTP.

    Loads the model, tokenizer and dataset, then trains with fixed
    logging, evaluation and seed settings (see the module constants).
    Logging and evaluation run every 10% of ``steps``. No checkpoints
    are saved during training.

    Args:
        model_id: HuggingFace ID or path to the model
        attention: Attention implementation
        seq_length: Length of the packed training sequences
        dataset_id: HuggingFace ID or path to the dataset. Must have a
            ``"train"`` split with a ``"text"`` column
        steps: Number of optimizer steps
        batch_size: Per-device training batch size
        lr: Peak learning rate
        lr_scheduler: Learning rate scheduler type
        warmup_ratio: Fraction of ``steps`` used for warmup
        optimizer: Optimizer name, as accepted by
            ``TrainingArguments.optim``
        gradient_accumulation_steps: Steps to accumulate gradients over
        max_grad_norm: Max gradient norm for clipping. 0 disables
            clipping
        eval_key: Dataset split used for evaluation. No evaluation if
            None
        dataset_name: Dataset config name
        mask_token: Token set as the tokenizer's mask token. Keeps the
            tokenizer's own mask token if None or empty
        mask_probability: Probability of selecting a token for
            prediction
        mask_replace_probability: Probability of replacing a selected
            token with the mask token
        random_replace_probability: Probability of replacing a selected
            token with a random token
        out_dir: Output directory for the model and stats. Defaults to
            ``./models/MNTP-<name>``, where ``<name>`` is the part of
            ``model_id`` after the last ``/``
        dtype: Dtype the model is loaded in
    """
    if not out_dir:
        model_name = model_id.rstrip("/").rsplit("/", 1)[-1]
        out_dir = Path.joinpath(Path.cwd(), "models", f"MNTP-{model_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(path=dataset_id, name=dataset_name)

    model = BidirectionalQwen3ModelForMNTP.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation=attention,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
    if mask_token:
        tokenizer.mask_token = mask_token

    collator = MNTPCollator(
        tokenizer=tokenizer,
        mask_probability=mask_probability,
        mask_replace_probability=mask_replace_probability,
        random_replace_probability=random_replace_probability,
    )

    trainer = MNTP(
        model=model,
        tokenizer=tokenizer,
        collator=collator,
        seq_length=seq_length,
        training_args=TrainingArguments(
            output_dir=str(out_dir),
            per_device_train_batch_size=batch_size,
            num_train_epochs=0,
            max_steps=steps,
            learning_rate=lr,
            lr_scheduler_type=lr_scheduler,
            warmup_steps=int(warmup_ratio * steps),
            optim=optimizer,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_grad_norm=max_grad_norm,
            bf16=True,
            torch_compile=True,
            logging_strategy=LOGGING_STRATEGY,
            logging_steps=int(LOGGING_STEPS_RATIO * steps),
            logging_first_step=LOGGING_FIRST_STEP,
            save_strategy=SAVE_STRATEGY,
            eval_strategy=EVAL_STRATEGY,
            eval_steps=int(EVAL_STEPS_RATIO * steps),
            eval_on_start=EVAL_ON_START,
            seed=SEED,
            data_seed=DATA_SEED,
        ),
        training_data=dataset["train"],
        eval_data=dataset[eval_key] if eval_key is not None else None,
        out_dir=out_dir,
    )

    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a transformer using MNTP.")

    parser.add_argument(
        "-m",
        "--model_id",
        type=str,
        required=True,
        help="HuggingFace ID or path to the model.",
    )
    parser.add_argument(
        "-a",
        "--attention",
        type=str,
        choices=["eager", "sdpa", "flash_attention_2"],
        required=True,
        help="Attention implementation.",
    )
    parser.add_argument(
        "-l",
        "--seq_length",
        type=int,
        required=True,
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "-d",
        "--dataset_id",
        type=str,
        required=True,
        help="HuggingFace ID or path to the dataset.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Dataset config name.",
    )
    parser.add_argument(
        "--eval_key",
        type=str,
        default=None,
        help="Dataset split used for evaluation. No evaluation if omitted.",
    )
    parser.add_argument(
        "--steps", type=int, default=1000, help="Number of training steps."
    )
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Per-device batch size."
    )
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate.")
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
        "--mask_token",
        type=str,
        default="_",
        help="Token used as mask token. Pass an empty string to keep the tokenizer's.",
    )
    parser.add_argument(
        "--mask_probability",
        type=float,
        default=0.2,
        help="Probability of selecting a token for masking.",
    )
    parser.add_argument(
        "--mask_replace_probability",
        type=float,
        default=0.8,
        help="Probability of replacing a selected token with the mask token.",
    )
    parser.add_argument(
        "--random_replace_probability",
        type=float,
        default=0.1,
        help="Probability of replacing a selected token with a random token.",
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
    run_mntp(**vars(args))
