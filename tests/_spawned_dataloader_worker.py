# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trains with the dataloader in this process and in a spawned one, as Windows starts them."""

import multiprocessing
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# A spawned process imports this file again.
_spoof.apply()


def train(workers, packing):
    import torch
    import unsloth  # noqa: F401, I001 -- before trl, which it patches
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
    torch.manual_seed(1)
    sizes = dict(hidden_size = 16, intermediate_size = 16, num_hidden_layers = 1, num_attention_heads = 2)
    model = LlamaForCausalLM(LlamaConfig(vocab_size = len(tokenizer), num_key_value_heads = 2, **sizes))
    model.max_seq_length = 64
    trainer = SFTTrainer(
        model = get_peft_model(model, LoraConfig(r = 2, target_modules = ["q_proj"])),
        processing_class = tokenizer,
        train_dataset = Dataset.from_dict(
            {"text": [f"row {i} counts to {'one two ' * (i % 5 + 1)}" for i in range(40)]}
        ),
        args = SFTConfig(
            output_dir = tempfile.mkdtemp(),
            per_device_train_batch_size = 2,
            max_steps = 3,
            logging_steps = 1,
            report_to = "none",
            save_strategy = "no",
            optim = "sgd",
            learning_rate = 0.1,
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            packing = packing,
            max_length = 64,
            dataset_text_field = "text",
            dataloader_num_workers = workers,
        ),
    )
    trainer.train()
    collator = trainer.data_collator
    wrapped = [name for name in vars(collator) if name.startswith("_unsloth") and "wrapped" in name]
    return wrapped, [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force = True)
    for packing in (False, True):
        here, spawned = train(0, packing), train(1, packing)
        print("RESULT", packing, here, spawned, flush = True)
        assert here == spawned and len(here[1]) == 3
        assert here[0], "Unsloth did not wrap this collator"
    print("SAME LOSSES")
