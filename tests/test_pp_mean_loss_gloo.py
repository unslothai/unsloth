# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Forwards that average the loss over one micro-batch under pipeline parallel: Gemma 4 on Transformers 5.5, Gemma 3, Qwen3-VL and Qwen3.5 before 5.17."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from tests._cp_tp_rl_runs import (  # noqa: F401
    close,
    reference,
    run_worker,
    skip_grpo_below_trl_0_24,
)

pytestmark = pytest.mark.timeout(900)


CONFIGS = {
    "mm:gemma3": "Gemma3Config",
    "mm:gemma4": "Gemma4Config",
    "mm:gemma4_e2b": "Gemma4Config",
    "mm:gemma4_moe": "Gemma4Config",
    "mm:qwen3_vl": "Qwen3VLConfig",
    "mm:qwen3_5": "Qwen3_5Config",
    "mm:qwen3_5_moe": "Qwen3_5MoeConfig",
}


def _two_stages_match_one_process(
    reference,
    kind,
    arch,
    args,
    steps = 1,
    **rewritten,
):
    pytest.importorskip("torch.distributed.pipelining")
    if not hasattr(pytest.importorskip("transformers"), CONFIGS[arch]):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    run = dict(four = False, gc = "unsloth", args = args)
    tmp, one = reference(kind, arch, 4, **run)
    if steps > 1:
        run["args"] = dict(args, gradient_accumulation_steps = steps)
    ranks = run_worker(tmp, kind, 4 // steps, arch, 2, "pp=2", **run, **rewritten)
    whole = dict(ranks[-1], grads = {}, state = {})
    for res in ranks:
        for name, grad in res["grads"].items():
            whole["grads"][name], whole["state"][name] = grad, res["state"][name]
    close(whole, one, (kind, arch))
    return ranks[-1]["forwards"]


@pytest.mark.parametrize("arch", CONFIGS)
def test_two_stages_match_one_process(reference, arch):  # noqa: F811
    _two_stages_match_one_process(reference, "sft", arch, {})


@pytest.mark.parametrize("arch", ["mm:gemma3", "mm:gemma4", "mm:qwen3_vl"])
def test_accumulated_steps_match_one_batch(reference, arch):  # noqa: F811
    """One process may weigh the steps equally: the whole batch at once is what they have to add up to."""
    _two_stages_match_one_process(reference, "sft", arch, {}, steps = 2)


@pytest.mark.parametrize("arch", ["mm:gemma3", "mm:gemma4", "mm:gemma4_moe", "mm:qwen3_5_moe"])
def test_the_forward_a_gpu_load_rewrites_is_not_scaled_again(reference, arch):  # noqa: F811
    module = "gemma4" if "gemma4" in arch else arch[3:]
    forwards = _two_stages_match_one_process(reference, "sft", arch, {}, rewritten = module)
    assert f"unsloth_compiled_module_{module}.py" in forwards, forwards


@pytest.mark.parametrize("kind", ["dpo", "grpo"])
def test_losses_the_trainer_computes_are_not_scaled(reference, kind):  # noqa: F811
    if kind == "grpo":
        skip_grpo_below_trl_0_24()
    _two_stages_match_one_process(reference, kind, "mm:gemma4", {})


def test_micro_batches_of_unequal_length_add_up_to_the_mean():
    from unsloth.models.pp_native import _token_share_of_mean_loss

    logits = torch.randn(4, 9, 11, requires_grad = True)
    labels = torch.randint(0, 11, (4, 9))
    labels[1, 3:] = -100
    mask = torch.ones(4, 9, dtype = torch.long)
    mask[2, 5:] = 0

    def mean(rows):
        kept = mask[rows][:, 1:] != 0
        return torch.nn.functional.cross_entropy(
            logits[rows][:, :-1][kept], labels[rows][:, 1:][kept]
        )

    items = int(((labels[:, 1:] != -100) & (mask[:, 1:] != 0)).sum())
    total = 0
    for row in range(4):
        out = SimpleNamespace(logits = logits[row : row + 1])
        kwargs = dict(labels = labels[row : row + 1], attention_mask = mask[row : row + 1])
        total = total + _token_share_of_mean_loss(out, mean([row]), kwargs, items, True)
    torch.testing.assert_close(total, mean([0, 1, 2, 3]))

    # Context parallel cuts rows and labels after the shift: the forward's own mean over such a shard is not used.
    kept = torch.where(mask[:, 1:] != 0, labels[:, 1:], -100)
    shifted = torch.nn.functional.pad(kept, (0, 1), value = -100)
    halves = [
        _token_share_of_mean_loss(
            SimpleNamespace(logits = logits[:, at]),
            None,
            dict(labels = labels[:, at], shift_labels = shifted[:, at]),
            items,
            True,
        )
        for at in (slice(0, 5), slice(5, 9))
    ]
    torch.testing.assert_close(sum(halves), mean([0, 1, 2, 3]))

    filler = dict(labels = torch.full((1, 9), -100), attention_mask = None)
    nan = torch.tensor(float("nan"))
    for out in (
        SimpleNamespace(logits = logits[:1]),
        (nan, logits[:1]),
    ):  # a tuple: return_dict = False
        loss = _token_share_of_mean_loss(out, nan, filler, items, False)
        loss.backward()
        assert loss == 0 and torch.isfinite(logits.grad).all()


OWN_MEAN = """
import torch
def forward(self, logits, targets, **kwargs):
    return torch.nn.functional.cross_entropy(logits, targets)
"""
SUMMED = """
def forward(self, logits, labels, **kwargs):
    return self.loss_function(logits, labels, **kwargs)
"""
WRAPPER = """
def wrap(original):
    def forward(self, *args, **kwargs):
        return original(self, *args, **kwargs)
    forward.__wrapped__ = original
    return forward
"""


def _load(tmp_path, monkeypatch, name, source):
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("wrapped", [False, True], ids = ["plain", "wrapped"])
@pytest.mark.parametrize("source, stops", [(OWN_MEAN, True), (SUMMED, False)], ids = ["mean", "sum"])
def test_a_wrapper_does_not_hide_an_unknown_mean(tmp_path, monkeypatch, source, stops, wrapped):
    from unsloth.models import pp_native

    forward = _load(tmp_path, monkeypatch, "stock_model", source).forward
    if wrapped:
        wrap = _load(tmp_path, monkeypatch, "unsloth_compiled_wrapper", WRAPPER).wrap
        forward = wrap(forward)
        assert pp_native._is_unsloth_function(forward)
    model = type("Model", (torch.nn.Module,), {"forward": forward})()
    if stops:
        with pytest.raises(ValueError, match = "take num_items_in_batch"):
            pp_native._check_loss_normalization(model)
    else:
        pp_native._check_loss_normalization(model)
