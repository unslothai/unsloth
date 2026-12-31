# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""RLOO scores the answers in one big batch and trains them in small ones: bf16 rounds differently."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("trl")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = r"""
import json, sys, tempfile
import unsloth
import torch, transformers
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from unsloth.models.rl import _patch_trl_rl_trainers
_patch_trl_rl_trainers("rloo_trainer")  # the trainer users get on a GPU
from trl.trainer import rloo_trainer as T
assert "Unsloth" in T.RLOOTrainer.__name__
iterations, dropout, runs = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])

backend = Tokenizer(models.WordLevel({f"x{i}": i for i in range(256)}, unk_token = "x3"))
backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "x0", eos_token = "x2", unk_token = "x3")
tokenizer.model_input_names = ["input_ids", "attention_mask"]
torch.manual_seed(0)
folder = tempfile.mkdtemp()
transformers.LlamaForCausalLM(transformers.LlamaConfig(
    vocab_size = 256, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, pad_token_id = 0, eos_token_id = 2, attention_dropout = dropout)).save_pretrained(folder)
model = transformers.LlamaForCausalLM.from_pretrained(folder, dtype = torch.bfloat16)
model.warnings_issued = {}
args = T.RLOOConfig(
    output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 1, gradient_accumulation_steps = 4,
    num_generations = 4, max_completion_length = 160, max_steps = iterations // runs, num_iterations = iterations,
    learning_rate = 1e-2, report_to = "none", lr_scheduler_type = "constant", use_cpu = True, bf16 = False, fp16 = False, logging_steps = 1,
    save_strategy = "no", epsilon = 0.9)
trainer = T.RLOOTrainer(
    model = model, reward_funcs = lambda completion_ids, **k: [float(sum(x) % 7) for x in completion_ids],
    args = args, processing_class = tokenizer, train_dataset = Dataset.from_list([{"prompt": "x5 x6 x9"}] * 4))
off, before = [0.0] * iterations, 0
compute = trainer._compute_loss
def observed(model, inputs):
    # Some CPUs round both batches alike, so the scores also differ by a known amount.
    inputs = {**inputs, "old_logps": inputs["old_logps"] + 0.01}
    loss, advantage = compute(model, inputs), float(inputs["advantages"][0])
    if advantage:  # one answer per batch and wide limits: loss = -ratio * advantage
        step = before + trainer.state.global_step
        off[step] = max(off[step], abs(float(loss) / -advantage - 1))
    return loss
trainer._compute_loss = observed
for _ in range(runs):
    trainer.train()
    before += trainer.state.global_step
print("SEEN", json.dumps(off))
"""


def _ratio_minus_one(
    tmp_path,
    iterations = 1,
    dropout = 0.0,
    runs = 1,
    **env,
):
    env = {
        **os.environ,
        "UNSLOTH_FORCE_CPU": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "UNSLOTH_COMPILE_DISABLE": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])),
        "UNSLOTH_COMPILE_LOCATION": str(tmp_path / "cache"),
        **env,
    }
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(iterations), str(dropout), str(runs)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
        cwd = tmp_path,
    )
    lines = [x for x in run.stdout.splitlines() if x.startswith("SEEN ")]
    assert run.returncode == 0 and lines, (run.stdout + run.stderr)[-3000:]
    return json.loads(lines[-1][5:])


@pytest.mark.parametrize("runs", [1, 2])  # a second train() counts its steps from 0 again
def test_the_ratio_is_one_until_the_first_update(tmp_path, runs):
    first, second = _ratio_minus_one(tmp_path, iterations = 2, runs = runs)
    assert first < 1e-6
    assert second > 1e-3  # the model changed: the old scores count again


def test_the_switch_and_dropout_keep_the_old_scores(tmp_path):
    assert _ratio_minus_one(tmp_path, UNSLOTH_RLOO_ON_POLICY_RATIO = "0")[0] > 1e-3
    assert _ratio_minus_one(tmp_path, dropout = 0.1)[0] > 1e-3
