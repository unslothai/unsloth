# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""device_map = "unsloth_balanced" plans each card against this process's VRAM budget
(torch.cuda.set_per_process_memory_fraction, which Studio's training worker sets before the load), not the
card's free bytes. Mocked CUDA queries on a meta Llama of about 9B parameters; no weights."""

import pytest
import torch

GiB = 1024**3
FREE, TOTAL = 22 * GiB, 24 * GiB


def _plan(monkeypatch, fractions):
    import sys

    # Other device map tests leave a stub planner module behind: plan with the real one.
    stub = sys.modules.get("unsloth_zoo.device_map_planner")
    if stub is not None and getattr(stub, "__file__", None) is None:
        monkeypatch.delitem(sys.modules, "unsloth_zoo.device_map_planner")
    import unsloth.models.loader_utils as LU
    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.setattr(LU, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(LU, "is_distributed", lambda: False, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i = None: (FREE, TOTAL))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda i = None: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_per_process_memory_fraction",
        lambda i = None: fractions[0 if i is None else int(getattr(i, "index", i) or 0)],
        raising = False,
    )
    cfg = LlamaConfig(
        hidden_size = 5120,
        intermediate_size = 13824,
        num_hidden_layers = 32,
        num_attention_heads = 40,
        num_key_value_heads = 8,
        vocab_size = 32000,
    )
    with torch.device("meta"):
        model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    sizes = {n: p.numel() * p.element_size() for n, p in model.named_parameters()}
    device_map = LU.resolve_unsloth_device_map(
        "unsloth_balanced",
        "llama-9b-like",
        planner_kwargs = {},
        planner_inputs = lambda: (model, None, []),
    )
    assert isinstance(device_map, dict), device_map
    per_device = {}
    for name, nbytes in sizes.items():
        key = max(
            (k for k in device_map if k == "" or name == k or name.startswith(k + ".")), key = len
        )
        per_device[device_map[key]] = per_device.get(device_map[key], 0) + nbytes
    return per_device


def test_balanced_plan_keeps_each_card_inside_its_process_budget(monkeypatch):
    pytest.importorskip("unsloth_zoo.device_map_planner")
    per_device = _plan(monkeypatch, {0: 8 / 24, 1: 1.0})
    # cuda:0 may only take 8 GiB: the planned weights must stay under it, the rest goes to cuda:1.
    assert per_device.get(0, 0) < 8 * GiB, {d: b / GiB for d, b in per_device.items()}
    assert per_device.get(1, 0) > per_device.get(0, 0)


def test_balanced_plan_without_a_fraction_is_unchanged(monkeypatch):
    pytest.importorskip("unsloth_zoo.device_map_planner")
    uncapped = _plan(monkeypatch, {0: 1.0, 1: 1.0})
    # Without a cap each card plans from its free bytes, so the split stays even as before.
    assert abs(uncapped[0] - uncapped[1]) < 1 * GiB, {d: b / GiB for d, b in uncapped.items()}


@pytest.mark.parametrize(
    "fraction, expected", [(1.0, FREE), (0.0, FREE), (8 / 24, 8 * GiB - 3 * GiB)]
)
def test_capped_free_bytes(monkeypatch, fraction, expected):
    import unsloth.models._utils as U

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i = None: (FREE, TOTAL))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i = None: 3 * GiB)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda i = None: fraction, raising = False
    )
    assert U.capped_cuda_free_bytes(0) == expected
