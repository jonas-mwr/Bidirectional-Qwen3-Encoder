# Bidirectional Qwen3 Encoder

Turns a Qwen3 decoder into a bidirectional text encoder with the LLM2Vec
recipe:

1. **Bidirectional attention.** `BidirectionalQwen3Model` loads any Qwen3
   checkpoint with full-sequence, non-causal attention.
2. **MNTP.** Masked next token prediction teaches the model to use the
   context that follows each token.
3. **Conversion.** `SentenceTransformerConverter` wraps the encoder in a
   mean-pooled, normalized SentenceTransformer.
4. **SimCSE.** Unsupervised contrastive training improves the embeddings.

Saved encoders include a copy of the model code, so they load with
`trust_remote_code=True` and don't need this package installed. Models can be used with the ``transformers`` and - after conversion - with the ``sentence-transformers`` libraries.

## Installation

```sh
uv add bidirectional-qwen3-encoder
# optional extras
uv add "bidirectional-qwen3-encoder[optimi]"      # torch-optimi optimizers
uv add "bidirectional-qwen3-encoder[plot]"        # PNG plots of training logs
```

To use `flash_attention_2`, install
[flash-attn](https://github.com/Dao-AILab/flash-attention) yourself.

## Use as a library

```python
from bidirectional_qwen3_encoder import (
    MNTP,
    STS_EVALUATOR_NAME,
    BidirectionalQwen3Config,
    BidirectionalQwen3Model,
    BidirectionalQwen3ModelForMNTP,
    MNTPCollator,
    PoolingStrategies,
    SentenceTransformerConverter,
    SimCSE,
)
```

Encode text with a bidirectional Qwen3:

```python
from transformers import AutoTokenizer

from bidirectional_qwen3_encoder import BidirectionalQwen3Model

model = BidirectionalQwen3Model.from_pretrained("Qwen/Qwen3-0.6B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

batch = tokenizer(["first text", "a second text"], padding=True, return_tensors="pt")
hidden = model(**batch).last_hidden_state
mask = batch["attention_mask"].unsqueeze(-1)
embeddings = (hidden * mask).sum(1) / mask.sum(1)
```

Run the full pipeline:

```python
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import losses
from transformers import AutoTokenizer, TrainingArguments

from bidirectional_qwen3_encoder import (
    MNTP,
    BidirectionalQwen3ModelForMNTP,
    MNTPCollator,
    SentenceTransformerConverter,
    SimCSE,
)

data = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

# 1. MNTP: saves the encoder backbone and tokenizer to out_dir
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", padding_side="right")
tokenizer.mask_token = "_"
MNTP(
    model=BidirectionalQwen3ModelForMNTP.from_pretrained("Qwen/Qwen3-0.6B"),
    tokenizer=tokenizer,
    collator=MNTPCollator(tokenizer),
    seq_length=512,
    training_args=TrainingArguments(max_steps=1000),
    training_data=data["train"],
    out_dir=Path("models/MNTP-Qwen3-0.6B"),
).train()

# 2. Convert to a SentenceTransformer
SentenceTransformerConverter(
    model_id="models/MNTP-Qwen3-0.6B",
    attention="sdpa",
    out_dir=Path("models/ST-MNTP-Qwen3-0.6B"),
    seq_length=512,
).convert()

# 3. SimCSE, with attention dropout for the two views of each text
model = SentenceTransformer(
    "models/ST-MNTP-Qwen3-0.6B",
    trust_remote_code=True,
    config_kwargs={"attention_dropout": 0.3},
)
SimCSE(
    model=model,
    loss=losses.CachedMultipleNegativesRankingLoss(model),
    training_args=SentenceTransformerTrainingArguments(max_steps=1000),
    training_data=data["train"],
    out_dir=Path("models/SimCSE-Qwen3-0.6B"),
).train()
```

When `out_dir` is set, `MNTP` and `SimCSE` also write a training log to
`<out_dir>/training_logs` (CSV, plus PNG plots with the `plot` extra).

## Scripts

`scripts/` wraps each step in a command-line script with fixed logging,
evaluation and seed settings. Run with `--help` for all options.

```sh
python scripts/mntp.py -m Qwen/Qwen3-0.6B -a sdpa -l 512 \
    -d Salesforce/wikitext --dataset_name wikitext-103-raw-v1 --eval_key validation
python scripts/to_st.py -m models/MNTP-Qwen3-0.6B -a sdpa -l 512
python scripts/sim_cse.py -m models/ST-MNTP-Qwen3-0.6B -a sdpa -l 512 \
    -d Salesforce/wikitext --dataset_name wikitext-103-raw-v1 --eval_key validation
```

Outputs go to `./models/<step>-<model name>` unless `-o` is given.
