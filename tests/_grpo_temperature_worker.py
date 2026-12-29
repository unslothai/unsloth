# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO steps whose config is changed for the next trial after the trainer was made, against a config of its own."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()


@pytest.mark.parametrize(
    "beta, loss_type, setting, next_value",
    [
        (0.0, "grpo", "temperature", 0.25),
        (0.04, "grpo", "temperature", 0.25),
        (0.0, "grpo", "loss_type", "cispo"),
        (0.0, "dr_grpo", "max_completion_length", 24),
    ],
)
def test_the_loss_uses_the_settings_of_the_rollout(tmp_path, beta, loss_type, setting, next_value):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastModel

    def run(change):
        torch.manual_seed(3407)
        model, tokenizer = FastModel.from_pretrained(
            "trl-internal-testing/tiny-Qwen3ForCausalLM",
            load_in_4bit = False,
            dtype = torch.float32,
            max_seq_length = 256,
            device_map = {"": "cpu"},
        )
        model = FastModel.get_peft_model(
            model, r = 4, target_modules = ["q_proj", "v_proj"], random_state = 3407
        )
        rollouts = []

        def reward(completions, completion_ids, **kwargs):
            rollouts.extend(completion_ids)
            return [float(sum(ids) % 7) for ids in completion_ids]

        args = GRPOConfig(
            output_dir = str(tmp_path),
            temperature = 1.0,
            beta = beta,
            loss_type = loss_type,
            per_device_train_batch_size = 2,
            num_generations = 2,
            max_completion_length = 6,
            max_steps = 2,
            learning_rate = 1e-2,
            max_grad_norm = 0.0,
            optim = "sgd",
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
        )
        rows = [{"prompt": [{"role": "user", "content": f"Say {w}."}]} for w in ("sun", "sea")]
        trainer = GRPOTrainer(
            model = model,
            processing_class = tokenizer,
            reward_funcs = reward,
            train_dataset = Dataset.from_list(rows),
            args = args,
        )
        if change:
            setattr(args, setting, next_value)  # for the next trial, before this one runs
        torch.manual_seed(3407)
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        trainer.train()
        after = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
        assert any(not torch.equal(before[n], after[n]) for n in after)
        return rollouts, after

    (tokens, want), (same_tokens, got) = run(False), run(True)
    assert tokens == same_tokens
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol = 0, atol = 1e-7)
