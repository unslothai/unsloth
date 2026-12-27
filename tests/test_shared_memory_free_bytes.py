# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DGX Spark: files in the page cache do not push a model off the GPU."""

import pytest
import torch
from unsloth.models import _uma_safetensors as uma, _utils

GiB = 1024**3
TOTAL, DRIVER_FREE, AVAILABLE = 121 * GiB, 1 * GiB, 100 * GiB


@pytest.fixture()
def card(monkeypatch):
    def _set(
        integrated = True,
        rocm = False,
        platform = "linux",
        headroom = None,
        kernel = "6.11.0-1016-nvidia",
    ):
        from unsloth.models import _async_checkpoint

        monkeypatch.setattr(uma, "is_integrated_unified_memory_gpu", lambda: integrated)
        monkeypatch.setattr(uma, "_is_rocm_torch", lambda _torch: rocm)
        monkeypatch.setattr(uma.sys, "platform", platform)
        monkeypatch.setattr(uma.platform, "release", lambda: kernel)
        monkeypatch.setattr(_async_checkpoint, "_cgroup_headroom", lambda: headroom)
        real_open = open
        meminfo = f"MemTotal: 1 kB\nMemAvailable: {AVAILABLE // 1024} kB\n"

        def fake_open(path, *args, **kwargs):
            import io
            return (
                io.StringIO(meminfo)
                if path == "/proc/meminfo"
                else real_open(path, *args, **kwargs)
            )

        monkeypatch.setattr(uma, "open", fake_open, raising = False)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d = None: (DRIVER_FREE, TOTAL))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d = None: 0)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d = None: 0)
        monkeypatch.setattr(_utils, "_memory_fraction", lambda d: 1.0)

    return _set


def test_cached_files_count_as_free(card):
    card()
    assert uma.free_with_cached_files(DRIVER_FREE, TOTAL) == AVAILABLE
    assert _utils.usable_cuda_bytes(0) == _utils.capped_cuda_free_bytes(0) == AVAILABLE


def test_a_container_limit_still_counts(card):
    card(headroom = 30 * GiB)
    assert uma.free_with_cached_files(DRIVER_FREE, TOTAL) == 30 * GiB


OTHER_MACHINES = [
    dict(integrated = False),
    dict(rocm = True),
    dict(platform = "win32"),
    dict(kernel = "6.6.87.2-microsoft-standard-WSL2"),
]


@pytest.mark.parametrize("case", OTHER_MACHINES)
def test_other_gpus_keep_the_driver_reading(card, case):
    card(**case)
    assert uma.free_with_cached_files(DRIVER_FREE, TOTAL) == DRIVER_FREE
    assert _utils.usable_cuda_bytes(0) == _utils.capped_cuda_free_bytes(0) == DRIVER_FREE


def _patched_get_max_memory(monkeypatch, budget):
    """The wrapper around a stand-in for the library's function, installed as at import."""
    import accelerate.utils as utils
    import accelerate.utils.modeling as modeling
    import transformers.integrations.accelerate as integration
    import transformers.modeling_utils as modeling_utils

    def real(max_memory = None):
        return dict(budget) if max_memory is None else max_memory

    for module in (utils, modeling, integration, modeling_utils):
        if hasattr(module, "get_max_memory"):
            monkeypatch.setattr(module, "get_max_memory", real)
    assert uma.patch_shared_memory_device_maps()
    patched = modeling.get_max_memory
    assert patched.__wrapped__ is real and utils.get_max_memory is patched
    assert uma.patch_shared_memory_device_maps() and modeling.get_max_memory is patched
    return patched


def test_unused_blocks_of_torch_stay_in_the_budget(card, monkeypatch):
    card()
    budget = {0: DRIVER_FREE + 5 * GiB, "cpu": 7}
    patched = _patched_get_max_memory(monkeypatch, budget)
    assert patched() == {0: AVAILABLE + 5 * GiB, "cpu": 7}


def test_the_callers_max_memory_is_kept(card, monkeypatch):
    card()
    asked = {0: 2 * GiB, "cpu": GiB}
    assert _patched_get_max_memory(monkeypatch, {})(asked) is asked
    assert asked == {0: 2 * GiB, "cpu": GiB}


@pytest.mark.parametrize("case", OTHER_MACHINES)
def test_other_machines_keep_the_budget_and_read_nothing_more(card, monkeypatch, case):
    card(**case)

    def refuse(*_args):
        raise AssertionError("a second driver reading")

    monkeypatch.setattr(torch.cuda, "mem_get_info", refuse)
    budget = {0: 3 * GiB, 1: 9 * GiB, "cpu": 7}
    assert _patched_get_max_memory(monkeypatch, budget)() == budget


@pytest.mark.parametrize("integrated", [True, False])
@pytest.mark.parametrize("strategy", ["sequential", "auto"])
def test_transformers_keeps_a_model_that_fits_on_the_chip(card, monkeypatch, strategy, integrated):
    import accelerate.utils.modeling as modeling
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers import modeling_utils
    from transformers.integrations import accelerate as integration

    # Transformers 4 keeps it in modeling_utils and takes a dtype last.
    place = getattr(integration, "_get_device_map", None)
    if place is None:

        def place(*args):
            return modeling_utils._get_device_map(*args, torch.bfloat16, None)

    card(integrated = integrated)
    monkeypatch.setattr(
        modeling, "get_torch_accelerator_backend", lambda: ("cuda", torch.cuda), raising = False
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, device = None, **k: tensor(*a, **k))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: type("P", (), {"is_integrated": int(integrated)})(),
    )
    config = LlamaConfig(
        hidden_size = 2048,
        intermediate_size = 8192,
        num_hidden_layers = 12,
        num_attention_heads = 16,
        vocab_size = 32000,
    )
    with torch.device("meta"):
        model = LlamaForCausalLM(config).to(torch.bfloat16)
    assert sum(p.numel() * 2 for p in model.parameters()) > DRIVER_FREE
    placed = set(place(model, strategy, None, None).values())
    assert placed == {0} if integrated else placed - {0}
