# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trl_fake_train_cpu import (  # noqa: E402, F401
    _cpu_only_torch,
    _load_plain,
    _require_stack,
)
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()


def _gradients(tmp_path):
    import peft
    import torch
    import trl
    from datasets import Dataset
    from transformers import TrainerCallback

    seen = {}

    class Record(TrainerCallback):
        def on_pre_optimizer_step(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            for name, param in model.named_parameters():
                if ".default." in name and param.grad is not None:
                    seen[name] = param.grad.detach().clone()

    model, tok = _load_plain()
    # A user's own model: the helper's fake for_training would skip Unsloth's setup.
    del model.for_training, model.for_inference
    torch.manual_seed(3407)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    rows = [
        dict(prompt = f"Hi {word}", completion = f" hello {word}", label = i % 2 == 0)
        for i, word in enumerate(("sun", "tree", "road", "fish"))
    ]
    trl.KTOTrainer(
        model = model,
        processing_class = tok,
        args = trl.KTOConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 4,
            max_steps = 1,
            gradient_checkpointing = False,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = True,
            fp16 = False,
            optim = "adamw_torch",
        ),
        train_dataset = Dataset.from_list(rows),
        callbacks = [Record()],
    ).train()
    return seen


# An outer autocast region keeps the cache between the two passes, even one that is switched off.
@pytest.mark.parametrize("around", [None, True, False])
def test_kto_trains_a_plain_model_without_gradient_checkpointing(tmp_path, around):
    import torch

    outer = contextlib.nullcontext()
    if around is not None:
        outer = torch.autocast("cpu", dtype = torch.bfloat16, enabled = around)
    with outer:
        seen = _gradients(tmp_path)
    assert len(seen) == 8
    assert any(bool(grad.any()) for name, grad in seen.items() if "lora_B" in name)


@pytest.mark.parametrize("weights", ["lora", "all"])
def test_a_pass_without_gradients_leaves_no_weights_behind(weights):
    import torch

    from unsloth.models.rl_replacements import _unsloth_no_grad_pass

    layer, x = torch.nn.Linear(4, 4), torch.randn(2, 4)
    layer.bias.requires_grad_(weights == "all")
    with torch.autocast("cpu", dtype = torch.bfloat16):
        with _unsloth_no_grad_pass():
            assert not layer(x).requires_grad
        layer(x).sum().backward()
    assert layer.weight.grad is not None and bool(layer.weight.grad.any())


def test_a_pass_inside_evaluation_keeps_the_cast_weights(monkeypatch):
    import torch

    from unsloth.models.rl_replacements import _unsloth_no_grad_pass

    cleared = []
    monkeypatch.setattr(torch, "clear_autocast_cache", lambda: cleared.append(1))
    with torch.no_grad():
        with _unsloth_no_grad_pass():
            pass
        assert not cleared and not torch.is_grad_enabled()
    with _unsloth_no_grad_pass():
        pass
    assert cleared and torch.is_grad_enabled()


@pytest.mark.parametrize(
    "name", ["prediction_step", "compute_reference_log_probs", "compute_ref_log_probs"]
)
def test_passes_that_no_training_pass_follows_stay_as_they_are(name):
    from unsloth.models.rl_replacements import kto_trainer_kl_pass_keeps_lora_grads as patch

    source = "        with torch.no_grad():\n            pass\n"
    assert patch(name, source) == source
    assert "_unsloth_no_grad_pass()" in patch("_compute_kl_logps", source)
