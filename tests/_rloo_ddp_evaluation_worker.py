# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One rank of test_rloo_ddp_evaluation.py: RLOO with LoRA dropout, evaluated after each step."""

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
cpu._fake_cpu_gpu(patch)
from unsloth import FastModel  # noqa: E402
import datasets  # noqa: E402
import trl  # noqa: E402

patch.setattr(torch, "compile", cpu._eager_compile)
torch._dynamo.config.disable = True
rank = int(os.environ["RANK"])
torch.distributed.init_process_group("gloo")

model, tokenizer = FastModel.from_pretrained(
    "trl-internal-testing/tiny-Qwen3ForCausalLM",
    load_in_4bit = False,
    dtype = torch.float32,
    max_seq_length = 128,
    device_map = {"": "cpu"},
)
model = FastModel.get_peft_model(
    model, r = 4, target_modules = ["q_proj", "v_proj"], lora_dropout = 0.1, random_state = 3407
)
phase, dropped = {"now": "train"}, {"train": 0, "evaluate": 0}


def count(module, args, output):
    dropped[phase["now"]] += module.training


drops = [m for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
assert drops
for module in drops:
    module.register_forward_hook(count)

rows = [
    {"prompt": [{"role": "user", "content": f"Say {w}."}]} for w in ("sun", "sea", "sky", "sand")
]
trainer = trl.RLOOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = lambda completions, **kwargs: [float(i) for i in range(len(completions))],
    train_dataset = datasets.Dataset.from_list(rows),
    eval_dataset = datasets.Dataset.from_list(rows[:2]),
    args = trl.RLOOConfig(
        output_dir = str(out / "run"),
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        num_generations = 2,
        max_completion_length = 4,
        max_steps = 2,
        eval_strategy = "steps",
        eval_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        bf16 = False,
        fp16 = False,
    ),
)
evaluate = trainer.evaluate
modes = []


def marked(*args, **kwargs):
    phase["now"] = "evaluate"
    before = trainer.model_wrapped.training
    try:
        return evaluate(*args, **kwargs)
    finally:
        phase["now"] = "train"
        modes.append([before, trainer.model_wrapped.training, trainer.model.training])


trainer.evaluate = marked
trainer.train()
wrapped = isinstance(trainer.model_wrapped, torch.nn.parallel.DistributedDataParallel)
(out / f"rank{rank}.json").write_text(json.dumps(dict(dropped, wrapped = wrapped, modes = modes)))
torch.distributed.destroy_process_group()
