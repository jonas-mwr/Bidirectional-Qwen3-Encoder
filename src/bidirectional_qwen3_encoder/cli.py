"""CLI for using the bidirectional-qwen3-encoder project."""

import json
from pathlib import Path
from typing import Annotated

import torch
import typer
from sentence_transformers import SentenceTransformerTrainingArguments
from transformers import TrainingArguments

from bidirectional_qwen3_encoder.llm2vec.mntp import MNTP
from bidirectional_qwen3_encoder.llm2vec.settings import (
    MNTPConfig,
    SimCSELossConfig,
    TextDatasetConfig,
)
from bidirectional_qwen3_encoder.llm2vec.sim_cse import SimCSE
from bidirectional_qwen3_encoder.utils.sentence_transformer import (
    SentenceTransformerConverter,
)
from bidirectional_qwen3_encoder.utils.types import (
    AttentionImplementations,
    PoolingStrategies,
)

app = typer.Typer(
    help="Command Line Utilities for converting a pretrained Qwen3 checkpoint to a bidirectional full-sequence attention encoder."
)


def load_json(
    ctx: typer.Context,
    value: Path | None,
) -> Path | None:
    """Loads cli arguments from a json config file.

    Nested objects are passed to the CLI as inline JSON strings.

    Args:
        ctx (typer.Context): CLI context
        value (Path | None): Path to json file. Returns early if None.

    Raises:
        typer.BadParameter: When json file cannot be opened
        typer.BadParameter: When json file is empty

    Returns:
        Path | None: Input value
    """
    if value is None or ctx.resilient_parsing:
        return value

    try:
        data = json.loads(value.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise typer.BadParameter(f"Cannot load JSON config: {exc}") from exc

    if not isinstance(data, dict):
        raise typer.BadParameter("The JSON file must contain an object.")

    data = {k: json.dumps(v) if isinstance(v, dict) else v for k, v in data.items()}

    ctx.default_map = {**(ctx.default_map or {}), **data}

    return value


def parse_json_config[T](cls: type[T], raw: str | None) -> T | None:
    """Parses config values from JSON."""
    if raw is None:
        return None

    try:
        return cls(**json.loads(raw))
    except (json.JSONDecodeError, TypeError) as e:
        raise typer.BadParameter(f"Invalid {cls.__name__} JSON: {e}") from e


def _parse_dtype(dtype: str) -> torch.dtype:
    value = getattr(torch, dtype, None)
    if not isinstance(value, torch.dtype):
        raise typer.BadParameter(
            f"Unknown torch dtype {dtype!r}.", param_hint="--dtype"
        )
    return value


@app.command(
    help="Converts a causal Qwen3 to a bidirectional full-sequence encoder using MNTP."
)
def mntp(  # noqa: D103
    name: Annotated[str, typer.Option(help="Friendly name for the model run")],
    model_id: Annotated[str, typer.Option(help="Model ID or path.")],
    attn_implementation: Annotated[
        AttentionImplementations,
        typer.Option(help="Attention backbone."),
    ],
    max_seq_length: Annotated[
        int, typer.Option(help="Maximum sequence length in tokens.")
    ],
    dataset_config: Annotated[
        str,
        typer.Option(
            help='HuggingFace Datasets config as inline JSON, e.g. \'{"dataset_id": "..."}\'.'
        ),
    ],
    training_args: Annotated[
        str | None,
        typer.Option(
            help="Transformers training arguments as inline JSON. Loads default values if None."
        ),
    ] = None,
    mntp_config: Annotated[
        str | None,
        typer.Option(
            help="Config parameters for MNTP training as inline JSON. Loads default values if None."
        ),
    ] = None,
    out_dir: Annotated[Path | None, typer.Option()] = None,
    dtype: Annotated[str, typer.Option()] = "bfloat16",
    json_file: Annotated[
        Path | None,
        typer.Option(
            "--json",
            callback=load_json,
            is_eager=True,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Load parameter values from a JSON file.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            help="Performs a dry-run for testing. Dumps MNTP config to a json object."
        ),
    ] = False,
) -> None:
    torch_dtype = _parse_dtype(dtype)

    dataset_cfg = parse_json_config(TextDatasetConfig, dataset_config)
    assert dataset_cfg is not None
    training_cfg = parse_json_config(TrainingArguments, training_args)
    mntp_cfg = parse_json_config(MNTPConfig, mntp_config)

    trainer = MNTP(
        name=name,
        model_id=model_id,
        attn_implementation=attn_implementation,
        max_seq_length=max_seq_length,
        dataset_config=dataset_cfg,
        training_args=training_cfg or TrainingArguments(),
        mntp_config=mntp_cfg or MNTPConfig(),
        out_dir=out_dir,
        dtype=torch_dtype,
    )

    if dry_run:
        conf = trainer.to_json()
        print(conf)
    else:
        trainer.train()


@app.command(
    "to-st",
    help="Converts a (bidirectional) Qwen3 checkpoint into a SentenceTransformer.",
)
def to_st(  # noqa: D103
    name: Annotated[str, typer.Option(help="Friendly name for the model.")],
    model_id: Annotated[
        str,
        typer.Option(help="Model ID or path, e.g. an LLM2Vec output directory."),
    ],
    attn_implementation: Annotated[
        AttentionImplementations,
        typer.Option(help="Attention backbone."),
    ],
    pooling: Annotated[
        PoolingStrategies,
        typer.Option(help="Pooling strategy over token embeddings."),
    ] = PoolingStrategies.MEAN,
    normalize: Annotated[
        bool,
        typer.Option(help="Append a Normalize module (unit-length embeddings)."),
    ] = True,
    max_seq_length: Annotated[
        int | None,
        typer.Option(help="Maximum sequence length in tokens. Model default if None."),
    ] = None,
    out_dir: Annotated[Path | None, typer.Option()] = None,
    dtype: Annotated[str, typer.Option()] = "bfloat16",
) -> None:
    converter = SentenceTransformerConverter(
        name=name,
        model_id=model_id,
        attn_implementation=attn_implementation,
        pooling=pooling,
        normalize=normalize,
        max_seq_length=max_seq_length,
        out_dir=out_dir,
        dtype=_parse_dtype(dtype),
    )
    converter.convert()


@app.command(
    help="Trains a SentenceTransformer with unsupervised SimCSE (e.g. the output of to-st)."
)
def simcse(  # noqa: D103
    name: Annotated[str, typer.Option(help="Friendly name for the model run")],
    model_id: Annotated[
        str,
        typer.Option(help="SentenceTransformer model ID or path, e.g. a to-st output."),
    ],
    dataset_config: Annotated[
        str,
        typer.Option(
            help='HuggingFace Datasets config as inline JSON, e.g. \'{"dataset_id": "..."}\'.'
        ),
    ],
    attn_implementation: Annotated[
        AttentionImplementations | None,
        typer.Option(help="Attention backbone. Model default if None."),
    ] = None,
    max_seq_length: Annotated[
        int | None,
        typer.Option(help="Maximum sequence length in tokens. Model default if None."),
    ] = None,
    training_args: Annotated[
        str | None,
        typer.Option(
            help="SentenceTransformer training arguments as inline JSON. Loads default values if None."
        ),
    ] = None,
    min_text_length: Annotated[
        int, typer.Option(help="Minimum length for samples to be included. In chars.")
    ] = 32,
    attention_dropout: Annotated[
        float,
        typer.Option(
            help="Dropout rate in the attention layers. Must be >0 for SimCSE."
        ),
    ] = 0.3,
    loss_config: Annotated[
        str | None,
        typer.Option(
            help="Config parameters for the CachedMNRL loss as inline JSON. Loads default values if None."
        ),
    ] = None,
    out_dir: Annotated[Path | None, typer.Option()] = None,
    dtype: Annotated[str, typer.Option()] = "bfloat16",
    json_file: Annotated[
        Path | None,
        typer.Option(
            "--json",
            callback=load_json,
            is_eager=True,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Load parameter values from a JSON file.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            help="Performs a dry-run for testing. Dumps SimCSE config to a json object."
        ),
    ] = False,
) -> None:
    torch_dtype = _parse_dtype(dtype)

    dataset_cfg = parse_json_config(TextDatasetConfig, dataset_config)
    assert dataset_cfg is not None
    training_cfg = parse_json_config(
        SentenceTransformerTrainingArguments, training_args
    )
    loss_cfg = parse_json_config(SimCSELossConfig, loss_config)

    trainer = SimCSE(
        name=name,
        model_id=model_id,
        loss_config=loss_cfg or SimCSELossConfig(),
        dataset_config=dataset_cfg,
        training_args=training_cfg or SentenceTransformerTrainingArguments(),
        min_text_length=min_text_length,
        attn_implementation=attn_implementation,
        max_seq_length=max_seq_length,
        attention_dropout=attention_dropout,
        out_dir=out_dir,
        dtype=torch_dtype,
    )

    if dry_run:
        print(trainer.to_json())
    else:
        trainer.train()


if __name__ == "__main__":
    app()
