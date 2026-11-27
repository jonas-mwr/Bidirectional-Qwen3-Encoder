# Bidirectional Qwen3 Encoder

## Usage

*Use the CLI:*

```sh
```

*Use as a library:*

```python
```

## Example Configurations

### MNTP

```json
{
    "name": "MNTP-Qwen3-0_6B",
    "model_id": "Qwen/Qwen3-0.6B",
    "attn_implementation": "sdpa",
    "max_seq_length": 256,
    "training_args": {
        "output_dir": null,
        "per_device_train_batch_size": 16,
        "num_train_epochs": 0.0,
        "max_steps": 1000,
        "learning_rate": 5e-05,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 50,
        "optim": "stable_adamw",
        "gradient_accumulation_steps": 8,
        "max_grad_norm": 0.0,
        "bf16": true,
        "torch_compile": true,
        "torch_compile_backend": null,
        "torch_compile_mode": "default",
        "use_cache": false,
        "torch_empty_cache_steps": null,
        "logging_strategy": "steps",
        "logging_steps": 50,
        "logging_first_step": true,
        "run_name": null,
        "eval_strategy": "steps",
        "eval_steps": 50,
        "per_device_eval_batch_size": 8,
        "eval_on_start": true,
        "save_strategy": "no",
        "seed": 42,
        "data_seed": 42,
        "use_cpu": false,
        "accelerator_config": {
            "split_batches": false,
            "dispatch_batches": null,
            "even_batches": true,
            "use_seedable_sampler": true,
            "non_blocking": false,
            "gradient_accumulation_kwargs": null
        }
    },
    "mntp_config": {
        "mask_token": "_",
        "mask_probability": 0.2,
        "mask_replace_probability": 0.8,
        "random_replace_probability": 0.1
    },
    "dataset_config": {
        "dataset_id": "Salesforce/wikitext",
        "dataset_config_name": "wikitext-103-raw-v1",
        "train_key": "train",
        "eval_key": "validation",
        "sentences_column": "text"
    },
    "out_dir": null,
    "dtype": "bfloat16"
}
```
