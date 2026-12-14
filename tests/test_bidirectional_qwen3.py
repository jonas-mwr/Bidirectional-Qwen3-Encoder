"""Tests for the bidirectional Qwen3 config, backbone and MNTP head."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel, Qwen3Config, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from bidirectional_qwen3_encoder import (
    BidirectionalQwen3Config,
    BidirectionalQwen3Model,
    BidirectionalQwen3ModelForMNTP,
)
from tests.fixtures import LONG_TEXT, load_tokenizer, save_tiny_qwen3

ATTENTIONS = ("eager", "sdpa")
BATCH = ["hello there", "a much longer second sentence than the first"]


def prefix_deltas(model: Qwen3Model, input_ids: torch.Tensor) -> torch.Tensor:
    """Per-position prefix change when the last token changes."""
    changed = input_ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % model.config.vocab_size

    original = model(input_ids=input_ids).last_hidden_state
    shifted = model(input_ids=changed).last_hidden_state

    return (original[0, :-1] - shifted[0, :-1]).abs().amax(dim=-1)


class TestBidirectionalQwen3(unittest.TestCase):
    """Bidirectional attention on a tiny random Qwen3 checkpoint."""

    @classmethod
    def setUpClass(cls) -> None:
        """Save a tiny causal Qwen3 checkpoint and load the encoder."""
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.checkpoint = save_tiny_qwen3(Path(cls._tmp.name))
        cls.tokenizer = load_tokenizer(padding_side="right")
        cls.model = cls.load(BidirectionalQwen3Model)

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the checkpoint."""
        cls._tmp.cleanup()
        super().tearDownClass()

    @classmethod
    def load[M](
        cls,
        model_cls: type[M],
        attention: str = "eager",
    ) -> M:
        """Load ``model_cls`` from the tiny checkpoint in eval mode."""
        return model_cls.from_pretrained(  # type: ignore[attr-defined]
            cls.checkpoint, attn_implementation=attention, dtype=torch.float32
        ).eval()

    def test_config_and_layers_are_bidirectional(self) -> None:
        """Causal and sliding-window settings are overridden."""
        source = Qwen3Config.from_pretrained(self.checkpoint)
        self.assertIn("sliding_attention", source.layer_types)  # type: ignore

        config = BidirectionalQwen3Config.from_pretrained(self.checkpoint)

        # The instance keeps the source "qwen3"; serialization does not.
        self.assertEqual(config.to_dict()["model_type"], "bidirectional_qwen3")
        self.assertFalse(config.is_causal)
        self.assertFalse(config.use_cache)
        self.assertIsNone(config.sliding_window)
        self.assertEqual(
            config.layer_types,
            ["full_attention"] * config.num_hidden_layers,
        )

        for layer in self.model.layers:
            attention = layer.self_attn
            self.assertIsInstance(attention, Qwen3Attention)
            self.assertFalse(attention.is_causal)  # type: ignore
            self.assertIsNone(attention.sliding_window)  # type: ignore

    @torch.inference_mode()
    def test_future_tokens_change_past_states(self) -> None:
        """Changing the last token changes every earlier hidden state.

        The text is longer than the source sliding window reaches, so
        the first position only sees the last token without a causal
        mask and without a sliding window. A causal ``Qwen3Model`` with
        the same weights is the control: its earlier hidden states must
        stay unchanged.
        """
        input_ids = self.tokenizer(LONG_TEXT, return_tensors="pt")["input_ids"]
        source = Qwen3Config.from_pretrained(self.checkpoint)
        self.assertGreater(
            input_ids.shape[1],
            source.num_hidden_layers * source.sliding_window,  # type: ignore
        )

        for attention in ATTENTIONS:
            with self.subTest(attention=attention):
                bidirectional = self.load(BidirectionalQwen3Model, attention)
                causal = self.load(Qwen3Model, attention)

                self.assertGreater(
                    prefix_deltas(bidirectional, input_ids).min().item(), 1e-3
                )
                self.assertLess(prefix_deltas(causal, input_ids).max().item(), 1e-6)

    @torch.inference_mode()
    def test_padding_is_ignored(self) -> None:
        """A padded row encodes like the same row without padding."""
        alone_ids = self.tokenizer(BATCH[0], return_tensors="pt")["input_ids"]
        length = alone_ids.shape[1]

        for attention in ATTENTIONS:
            model = self.load(BidirectionalQwen3Model, attention)
            alone = model(input_ids=alone_ids).last_hidden_state[0]

            for padding_side in ("right", "left"):
                with self.subTest(attention=attention, padding_side=padding_side):
                    tokenizer = load_tokenizer(padding_side=padding_side)
                    batch = tokenizer(BATCH, padding=True, return_tensors="pt")
                    self.assertLess(length, batch["input_ids"].shape[1])

                    hidden = model(**batch).last_hidden_state[0]
                    padded = (
                        hidden[:length] if padding_side == "right" else hidden[-length:]
                    )

                    torch.testing.assert_close(padded, alone, atol=1e-5, rtol=0)

    @torch.inference_mode()
    def test_save_and_reload(self) -> None:
        """A saved encoder ships its code and reloads via AutoModel."""
        with tempfile.TemporaryDirectory() as tmp:
            self.model.save_pretrained(tmp)

            config = json.loads(Path(tmp, "config.json").read_text())
            self.assertEqual(config["model_type"], "bidirectional_qwen3")
            self.assertIn("AutoModel", config["auto_map"])
            self.assertTrue(Path(tmp, "bidirectional_qwen3.py").is_file())

            reloaded = AutoModel.from_pretrained(
                tmp,
                attn_implementation="eager",
                dtype=torch.float32,
            ).eval()

        self.assertIsInstance(reloaded, BidirectionalQwen3Model)

        batch = self.tokenizer(BATCH, padding=True, return_tensors="pt")
        torch.testing.assert_close(
            reloaded(**batch).last_hidden_state,
            self.model(**batch).last_hidden_state,
        )

    @torch.inference_mode()
    def test_mntp_loss_matches_reference(self) -> None:
        """MNTP loss is shifted cross-entropy on labelled tokens."""
        model = self.load(BidirectionalQwen3ModelForMNTP)
        batch = self.tokenizer(BATCH, padding=True, return_tensors="pt")
        input_ids = batch["input_ids"]

        positions = torch.arange(input_ids.shape[1])
        keep = batch["attention_mask"].bool() & (positions % 2 == 1)
        labels = input_ids.masked_fill(~keep, -100)

        logits = model(**batch).logits
        loss = model(**batch, labels=labels).loss

        self.assertEqual(logits.shape, (*input_ids.shape, model.config.vocab_size))

        reference = F.cross_entropy(
            logits[:, :-1].flatten(0, 1).float(),
            labels[:, 1:].flatten(),
            ignore_index=-100,
        )
        torch.testing.assert_close(loss, reference)

        # Gradient accumulation: normalize by the global target count.
        supervised = labels[:, 1:].ne(-100).sum()
        num_items = supervised * 3
        accumulated = model(**batch, labels=labels, num_items_in_batch=num_items).loss
        torch.testing.assert_close(accumulated, reference * supervised / num_items)

        # A batch without targets has zero loss, not NaN.
        empty = model(**batch, labels=torch.full_like(labels, -100)).loss
        torch.testing.assert_close(empty, torch.tensor(0.0))


if __name__ == "__main__":
    unittest.main()
