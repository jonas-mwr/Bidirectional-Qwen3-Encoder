"""Converts training configurations into JSON-serializable values."""

from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

import torch
from transformers import TrainingArguments


def _to_serializable(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, TrainingArguments):
        return _to_serializable(value.to_dict())
    if is_dataclass(value) and not isinstance(value, type):
        return _to_serializable(asdict(value))

    return repr(value)
