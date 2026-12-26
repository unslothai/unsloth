# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A packed batch that fails its check on single tokens stays packed only if its texts provably do not see each other."""

import inspect
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_grpo_pack_past_window as window  # noqa: E402
from test_grpo_packing_leak_probe import packing_module  # noqa: E402, F401

LENGTHS = [25, 40, 8, 30]


def _model(
    name,
    monkeypatch,
    mixes = False,
):
    monkeypatch.setattr(window._packing(), "_flash_takes_window", lambda *args: True, raising = False)
    model = window._tiny(name, impl = "eager" if name == "gpt_oss" else "sdpa").train()
    window._namespace()[window.HELPER](window._trainer(), model)
    if mixes:
        for layer in model.model.layers:
            attention = layer.self_attn
            monkeypatch.setattr(
                attention, "forward", window._mixes_documents(attention, lambda attention: True)
            )
    return model


@pytest.mark.parametrize("mixes", [False, True])
@pytest.mark.parametrize("name", ["gpt_oss", "mistral"])
def test_gradients_tell_whether_texts_see_each_other(name, mixes, packing_module, monkeypatch):
    model = _model(name, monkeypatch, mixes)
    kept = {n: torch.full_like(p, 2.0) for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        p.grad = kept[n]
    random = torch.get_rng_state()
    ids = torch.randint(3, 200, (1, sum(LENGTHS)), generator = torch.Generator().manual_seed(1))
    assert window._packing().packed_texts_stay_apart(model, ids, LENGTHS) is not mixes
    # The check leaves no trace: gradients, hooks and the random state are as before.
    assert all(p.grad is kept[n] and bool((p.grad == 2).all()) for n, p in model.named_parameters())
    assert not model.get_input_embeddings()._forward_hooks
    assert torch.equal(torch.get_rng_state(), random)


def _batch():
    rows, width = len(LENGTHS), max(LENGTHS)
    ids = torch.randint(3, 200, (rows, width), generator = torch.Generator().manual_seed(1))
    keep = torch.arange(width)[None] >= width - torch.tensor(LENGTHS)[:, None]
    ref = -torch.rand(rows, width)
    return ids, keep, ref, keep.float()


@pytest.mark.parametrize(
    "case, passes", [("one token", True), ("one row", False), ("mixes", False), ("off", False)]
)
def test_one_outlier_is_rounding_only_without_a_leak(case, passes, packing_module, monkeypatch):
    rl = pytest.importorskip("unsloth.models.rl_replacements")
    model = _model("gpt_oss", monkeypatch, mixes = case == "mixes")
    monkeypatch.setenv("UNSLOTH_GRPO_PACKING_ROUNDING", "0" if case == "off" else "1")
    ids, keep, ref, cmask = _batch()
    result = ref.clone()
    if case == "one row":
        result[3] -= 0.5
    result[1, -5] -= 6.9
    args = model, ids, keep, LENGTHS, [(0, 4)], result, ref, cmask
    assert rl._unsloth_seq_packing_rounding(*args) is passes
    assert getattr(model, "_unsloth_seq_packing_rounding_passes", 0) == int(passes)


def test_the_generated_trainer_and_the_loss_use_the_check():
    rl = pytest.importorskip("unsloth.models.rl_replacements")
    zoo = pytest.importorskip("unsloth_zoo.rl_replacements")
    patched = rl._patch_grpo_accumulated_loss_moe_noise(
        inspect.getsource(zoo.grpo_accumulated_loss)
    )
    if "_pack_diff < 7e-1" not in patched:
        pytest.skip("installed unsloth_zoo has no grad packing verify")
    call = "_unsloth_seq_packing_rounding(unwrapped_model, input_ids, _pack_keep, _pack_lengths_cpu"
    assert call in patched
    compile(patched, "<patched grpo_accumulated_loss>", "exec")
    items = [item for item in rl.RL_PRE_ITEMS["grpo_trainer"] if isinstance(item, str)]
    assert any("def _unsloth_seq_packing_rounding(" in item for item in items)
