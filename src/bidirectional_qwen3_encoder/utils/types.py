"""Common types used throughout the project."""

from enum import StrEnum


class PoolingStrategies(StrEnum):
    """Supported pooling strategies."""

    MAX = "max"
    MEAN = "mean"
    MEAN_SQRT_LEN_TOKENS = "mean_sqrt_len_tokens"
    WEIGHTED_MEAN = "weightedmean"
