"""Settings dataclasses holding configuration for LLM2Vec training."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class TextDatasetConfig:
    """Config of text dataset.

    Attributes:
        dataset_id (str): Name of HF dataset or local path
        dataset_config_name (str | None): Name of dataset config
        train_key (str): Name of the train split
        eval_key (str | None): Name of the validation split
        sentences_column (str): Column holding sentences
    """

    dataset_id: str
    dataset_config_name: str | None = None
    train_key: str = "train"
    eval_key: str | None = "validation"
    sentences_column: str = "text"


@dataclass(frozen=True)
class STSEvalConfig:
    """Config of an STS dataset for embedding similarity evaluation.

    Attributes:
        dataset_id (str): Name of HF dataset or local path
        dataset_config_name (str | None): Name of dataset config
        split (str): Name of the evaluation split
        sentence1_column (str): Column holding the first sentences
        sentence2_column (str): Column holding the second sentences
        score_column (str): Column holding gold similarity scores
    """

    dataset_id: str = "sentence-transformers/stsb"
    dataset_config_name: str | None = None
    split: str = "validation"
    sentence1_column: str = "sentence1"
    sentence2_column: str = "sentence2"
    score_column: str = "score"


@dataclass
class MNTPConfig:
    """Configuration for the MNTP data collator.

    Attributes:
        mask_token (str | None): Mask token.
            Must be set, if tokenizer has no mask token
        mask_probability (float): Probability that a token is masked
        mask_replace_probability (float): Probability that a selected
            token is masked using the ``mask_token``
        random_replace_probability (float): Probability that a selected
            token is masked using a random token
    """

    mask_token: str | None = "_"
    mask_probability: float = 0.2
    mask_replace_probability: float = 0.8
    random_replace_probability: float = 0.1


@dataclass
class SimCSELossConfig:
    """Config values for SimCSE training using cached MNRL."""

    scale: float = 20.0
    mini_batch_size: int = 32
    directions: tuple[
        Literal["query_to_doc", "query_to_query", "doc_to_query", "doc_to_doc"], ...
    ] = (
        "query_to_doc",
        "doc_to_query",
    )
    partition_mode: Literal["joint", "per_direction"] = "joint"
    hardness_mode: (
        Literal["in_batch_negatives", "hard_negatives", "all_negatives"] | None
    ) = "in_batch_negatives"
    hardness_strength: float = 9.0
