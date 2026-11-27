"""Bidirectional full-sequence attention Qwen3 backbones.

``BidirectionalQwen3Model`` class with bidirectional full-sequence
attention built from a pretrained Qwen3 checkpoint. Enables use of a
Qwen3 backbone for text representation tasks, such as dense retrieval.

``BidirectionalQwen3Config`` config class for use and registration with
``AutoModel`` and ``sentence-transformers``.

``BidirectionalQwen3ModelForMNTP`` with LM head for efficient MNTP
training in a LLM2Vec decoder-to-encoder conversion pipeline.

Saved checkpoints ship a copy of this module (``auto_map`` in
``config.json``). They load with plain ``AutoModel`` with
``trust_remote_code=True``.

Examples:
    Build an encoder from any Qwen3 checkpoint with ``transformers``::

        from transformers import AutoTokenizer
        from bidirectional_qwen3_encoder.model import (
            BidirectionalQwen3Model,
        )

        model_id = "Qwen/Qwen3-0.6B"
        model = BidirectionalQwen3Model.from_pretrained(model_id)
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        batch = tokenizer(
            ["first text", "a second text"],
            padding=True,
            return_tensors="pt",
        )
        hidden = model(**batch).last_hidden_state  # (B, T, H)
        mask = batch["attention_mask"].unsqueeze(-1)
        embeddings = (hidden * mask).sum(1) / mask.sum(1)  # mean pool

        model.save_pretrained("my-encoder")
        tokenizer.save_pretrained("my-encoder")

    Load a saved checkpoint with ``AutoModel``::

        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            "my-encoder", trust_remote_code=True
        )

    Build a ``sentence-transformers`` model from a saved checkpoint::

        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer.modules import (
            Normalize,
            Pooling,
            Transformer,
        )

        transformer = Transformer("my-encoder", max_seq_length=512)
        pooling = Pooling(
            transformer.get_embedding_dimension(), pooling_mode="mean"
        )
        model = SentenceTransformer(
            modules=[transformer, pooling, Normalize()]
        )
        embeddings = model.encode(["first text", "a second text"])
        model.save("my-st-encoder")
"""

from typing import TypedDict, Unpack, cast

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoConfig,
    AutoModel,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3Model,
    Qwen3PreTrainedModel,
)
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention


class MNTPForwardKwargs(TypedDict, total=False):
    """Extra kwargs of ``BidirectionalQwen3ModelForMNTP.forward``."""

    output_attentions: bool | None
    output_hidden_states: bool | None
    num_items_in_batch: torch.Tensor | None


@strict
class BidirectionalQwen3Config(Qwen3Config):
    """Qwen3 config for bidirectional full-sequence attention.

    The dedicated ``model_type`` lets ``AutoModel``
    (and thereby SentenceTransformers) load saved checkpoints as
    ``BidirectionalQwen3Model`` instead of the causal ``Qwen3Model``.
    Any Qwen3 config can be loaded into this class.
    """

    model_type = "bidirectional_qwen3"
    use_cache: bool = False

    def __post_init__(self, **kwargs: dict) -> None:
        """Enables bidirectional full-sequence attention."""
        self.use_cache = False
        self.use_sliding_window = False
        self.sliding_window = None
        self.layer_types = ["full_attention"] * self.num_hidden_layers
        super().__post_init__(**kwargs)
        self.is_causal = False


class BidirectionalQwen3Model(Qwen3Model):
    """Qwen3 backbone with full-sequence bidirectional attention.

    Do not use with ``use_cache=True``, ``past_key_values``, or
    ``return_dict=False``. Use custom masks carefully.
    """

    config_class = BidirectionalQwen3Config

    def __init__(self, config: BidirectionalQwen3Config) -> None:
        """Bidirectional full-sequence attention Qwen3 backbone.

        Args:
            config (BidirectionalQwen3Config): Model config

        Raises:
            TypeError: If attention layers are not Qwen3Attention
        """
        config.architectures = [type(self).__name__]

        super().__init__(config)

        for layer in self.layers:
            attention = layer.self_attn

            if not isinstance(attention, Qwen3Attention):
                raise TypeError(
                    f"Expected Qwen3Attention, got {type(attention).__name__}"
                )

            attention.is_causal = False
            attention.sliding_window = None


class BidirectionalQwen3ModelForMNTP(Qwen3ForCausalLM):
    """`BidirectionalQwen3Model` with linear head for MNTP training."""

    config_class = BidirectionalQwen3Config

    def __init__(self, config: BidirectionalQwen3Config) -> None:
        """`BidirectionalQwen3Model` with linear head for MNTP training.

        Args:
            config (BidirectionalQwen3Config): Model config
        """
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = BidirectionalQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[MNTPForwardKwargs],
    ) -> CausalLMOutputWithPast:
        """Forward pass for MNTP loss computation.

        Only keeps selected logits to reduce memory consumption.

        Args:
            input_ids (torch.LongTensor | None, optional):
                Input token IDs of shape (batch_size, sequence_length).
                Provide exactly one of input_ids or inputs_embeds.
            attention_mask (torch.Tensor | None, optional):
                2D padding mask of shape (batch_size, sequence_length),
                with 1 for valid tokens and 0 for padding tokens.
            position_ids (torch.LongTensor | None, optional):
                Position indices for the input tokens of shape
                (batch_size, sequence_length) or (1, sequence_length)
                for positions shared across the batch.
                If None, positions are generated automatically.
            past_key_values (Cache | None, optional):
                KV cache from a previous forward pass. Unsupported.
            inputs_embeds (torch.FloatTensor | None, optional):
                Input embeddings of shape
                (batch_size, sequence_length, hidden_size),
                supplied instead of input_ids.
                Provide exactly one of input_ids or inputs_embeds.
            labels (torch.LongTensor | None, optional):
                Labels for MNTP computation.
            use_cache (bool | None, optional):
                Whether to use KV caching. Unsupported.
            logits_to_keep (int | torch.Tensor, optional):
                Which logits to keep.

        Returns:
            CausalLMOutputWithPast: Model outputs
        """
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)

        hidden: torch.Tensor = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        ).last_hidden_state

        if labels is None:
            hidden = slice_logits_to_keep(hidden, logits_to_keep)
            return CausalLMOutputWithPast(logits=self.lm_head(hidden))

        targets = labels[:, 1:]
        supervised = targets.ne(-100)

        selected = hidden[:, :-1][supervised]
        logits = self.lm_head(selected).float()

        loss = F.cross_entropy(logits, targets[supervised], reduction="sum")
        denominator = (
            num_items_in_batch if num_items_in_batch else supervised.sum().clamp(min=1)
        )
        loss = loss / denominator

        return CausalLMOutputWithPast(loss=cast(torch.FloatTensor, loss))


AutoConfig.register(
    BidirectionalQwen3Config.model_type, BidirectionalQwen3Config, exist_ok=True
)
AutoModel.register(BidirectionalQwen3Config, BidirectionalQwen3Model, exist_ok=True)

BidirectionalQwen3Config.register_for_auto_class()
BidirectionalQwen3Model.register_for_auto_class("AutoModel")
