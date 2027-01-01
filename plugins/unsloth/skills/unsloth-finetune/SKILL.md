---
name: unsloth-finetune
description: Fine-tune and export models with Unsloth Core (FastLanguageModel), `unsloth train` / `unsloth export`, or legacy `unsloth-cli.py`. Use for LoRA/QLoRA, SFT, GGUF export, save_pretrained_merged, GRPO/RL notebooks, or pip-based Unsloth training code.
---

# Unsloth fine-tuning (Core)

Use Unsloth Core for code-based training. Prefer the public Python API and the
documented CLI. Free Colab/Kaggle notebooks: https://unsloth.ai/docs/get-started/unsloth-notebooks

## Python API (canonical pattern)

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b",
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)
```

Train with TRL (`SFTTrainer` / `SFTConfig`) as in the notebooks and
`unsloth-cli.py`. After training, export with the methods Unsloth attaches to the
model (see `unsloth/save.py`):

- `model.save_pretrained_merged(path, tokenizer, save_method=...)`
- `model.push_to_hub_merged(...)`
- `model.save_pretrained_gguf(path, tokenizer, quantization_method=...)`
- `model.push_to_hub_gguf(...)`

Ask for current `save_method` / quantization choices from `--help`, notebooks, or
https://unsloth.ai/docs rather than guessing.

## CLI: `unsloth train` / `unsloth export`

After Studio/Core install:

```bash
unsloth train --help
unsloth train --config path/to/config.yaml   # CLI flags override config
unsloth train --dry-run                      # print resolved config only
unsloth export --help
unsloth list-checkpoints
```

`unsloth train` accepts `--hf-token` / `HF_TOKEN` and `--wandb-token` /
`WANDB_API_KEY`. Export flags include `--format`, `--quantization`,
`--push-to-hub`, `--repo-id`, `--max-seq-length`, `--load-in-4bit`,
`--adapter-format`, `--private`.

## Legacy starter: `unsloth-cli.py`

Repo-root script for a self-contained SFT run. Full options:

```bash
python unsloth-cli.py --help
```

Example shape from the script docstring (defaults exist for most flags):

```bash
python unsloth-cli.py \
  --model_name "unsloth/llama-3-8b" \
  --max_seq_length 8192 \
  --load_in_4bit \
  --r 64 --lora_alpha 32 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 8 \
  --max_steps 400 \
  --output_dir "outputs" \
  --save_model --save_path "model"
```

## RL / GRPO

Use the published notebooks and
https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide — do not invent
trainer APIs. Patch helpers such as `PatchFastRL` live in the Unsloth package when
the RL stack is installed.

## AMD / Intel / Blackwell / DGX Spark

Follow the install guides linked from the README (AMD, NPU, Intel, Blackwell, DGX
Spark). Do not assume CUDA-only commands on those hosts.
