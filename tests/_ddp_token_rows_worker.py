# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import sys
from pathlib import Path

import torch

out = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
import test_trl_fake_train_cpu as cpu  # noqa: E402
import pytest  # noqa: E402

patch = pytest.MonkeyPatch()
# FastLanguageModel builds its rotary tables on the current device, given as a number.
_is_cuda_device = cpu._is_cuda_dev
cpu._is_cuda_dev = lambda device: type(device) is int or _is_cuda_device(device)
cpu._fake_cpu_gpu(patch)
from unsloth import FastLanguageModel  # noqa: E402
import datasets  # noqa: E402
import trl  # noqa: E402

patch.setattr(torch, "compile", cpu._eager_compile)
torch._dynamo.config.disable = True
rank = int(os.environ["RANK"])
torch.distributed.init_process_group("gloo")

name = "trl-internal-testing/tiny-Qwen3ForCausalLM"
if sys.argv[2] == "gemma3n":
    # Up to transformers 5.5.4 its last two layers have a k_proj / v_proj that they never run.
    from transformers import AutoTokenizer, Gemma3nForCausalLM, Gemma3nTextConfig

    tokenizer = AutoTokenizer.from_pretrained(name)
    config = Gemma3nTextConfig(
        vocab_size = len(tokenizer),
        vocab_size_per_layer_input = len(tokenizer),
        hidden_size = 32,
        hidden_size_per_layer_input = 2,
        intermediate_size = [64] * 4,
        num_hidden_layers = 4,
        num_attention_heads = 1,
        num_key_value_heads = 1,
        head_dim = 32,
        num_kv_shared_layers = 2,
        laurel_rank = 8,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        activation_sparsity_pattern = [0.0] * 4,
        pad_token_id = tokenizer.pad_token_id,
        bos_token_id = None,
        eos_token_id = tokenizer.eos_token_id,
    )
    name = str(out / "model")
    if rank == 0:
        torch.manual_seed(0)
        Gemma3nForCausalLM(config).save_pretrained(name)
        tokenizer.save_pretrained(name)
    torch.distributed.barrier()

model, tokenizer = FastLanguageModel.from_pretrained(
    name,
    load_in_4bit = False,
    dtype = torch.float32,
    max_seq_length = 64,
    device_map = {"": "cpu"},
)
tags = [tokenizer.convert_tokens_to_ids(t) for t in ("<|fim_prefix|>", "<|fim_suffix|>")]
model = FastLanguageModel.get_peft_model(
    model,
    r = 4,
    target_modules = ["q_proj", "v_proj", "gate_proj"],
    trainable_token_indices = {"embed_tokens": tags},
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)
# The first batch has no tag on either rank; a later one has it on one rank only.
rows = [{"text": f"{'<|fim_prefix|>' if i == 5 else ''}The sky is blue {i}."} for i in range(8)]
trainer = trl.SFTTrainer(
    model = model,
    processing_class = tokenizer,
    train_dataset = datasets.Dataset.from_list(rows),
    args = trl.SFTConfig(
        output_dir = str(out / "run"),
        dataset_text_field = "text",
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 1,
        max_steps = 4,
        learning_rate = 1e-2,
        warmup_steps = 0,
        optim = "sgd",
        max_grad_norm = 0.0,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        bf16 = False,
        fp16 = False,
    ),
)
before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
trainer.train()
after = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
result = dict(
    wrapped = isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel),
    trained = [n for n in after if not torch.equal(before[n], after[n])],
    weights = torch.cat([p.flatten() for p in after.values()]).tolist(),
)
(out / f"rank{rank}.json").write_text(json.dumps(result), encoding = "utf-8")
torch.distributed.destroy_process_group()
