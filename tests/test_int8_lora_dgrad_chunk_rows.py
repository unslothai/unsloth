# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest

IL = pytest.importorskip("unsloth.kernels.int8_lora")


def test_chunk_rows_cap_without_free_memory():
    rows = IL._dgrad_chunk_rows(16384, 2560, 9728)
    assert rows % IL._UNROT_BLOCK_M == 0 and rows * (2560 + 4 * 9728) <= IL._DGRAD_ACC_BYTES
    assert (rows + IL._UNROT_BLOCK_M) * (2560 + 4 * 9728) > IL._DGRAD_ACC_BYTES


@pytest.mark.parametrize("free_mb", [64, 300, 1000, 1 << 20])
def test_chunk_rows_follow_free_memory(free_mb):
    N, K = 2560, 9728
    free = free_mb << 20
    rows = IL._dgrad_chunk_rows(16384, N, K, free)
    budget = min(IL._DGRAD_ACC_BYTES, free // IL._DGRAD_FREE_SHARE)
    assert rows % IL._UNROT_BLOCK_M == 0 and rows * (N + 4 * K) <= budget
    assert rows <= IL._dgrad_chunk_rows(16384, N, K)


@pytest.mark.parametrize("free", [0, -5, 1000])
def test_chunk_rows_floor_is_one_block(free):
    assert IL._dgrad_chunk_rows(16384, 2560, 9728, free) == IL._UNROT_BLOCK_M


def test_wide_layers_keep_the_16bit_base():
    import torch

    def why(i, o):
        lin = torch.nn.Linear(i, o, bias = False, device = "meta", dtype = torch.float16)
        lin.weight.requires_grad_(False)
        return IL.eligible_base(lin) or ""

    wide = IL._INT32_SAFE_REDUCE + IL.GROUP
    assert "int32-safe" in why(wide, 4096)
    assert "int32-safe" in why(4096, wide)
    assert "int32-safe" not in why(4096, IL._INT32_SAFE_REDUCE)


def _fake_cuda(monkeypatch, free, total, reserved, allocated, fraction):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free, total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: allocated)
    if fraction is None:
        monkeypatch.delattr(torch.cuda, "get_per_process_memory_fraction", raising = False)
    else:
        monkeypatch.setattr(
            torch.cuda,
            "get_per_process_memory_fraction",
            lambda device = None: fraction,
            raising = False,
        )


def test_free_bytes_respect_the_process_memory_fraction(monkeypatch):
    # set_per_process_memory_fraction(0.25) on a 16 GB card with 12 GB free: this process may use 4 GB, 3.5 GB in use.
    gb = 1 << 30
    total, allocated = 16 * gb, 3 * gb + gb // 2
    _fake_cuda(
        monkeypatch,
        free = 12 * gb,
        total = total,
        reserved = allocated,
        allocated = allocated,
        fraction = 0.25,
    )
    usable = int(total * 0.25) - allocated
    assert IL._free_device_bytes(0) == usable
    N, K = 2560, 9728
    rows = IL._dgrad_chunk_rows(16384, N, K, IL._free_device_bytes(0))
    assert rows * (N + 4 * K) <= usable // IL._DGRAD_FREE_SHARE


@pytest.mark.parametrize("fraction", [None, 1.0])
def test_free_bytes_without_a_fraction_cap(monkeypatch, fraction):
    gb = 1 << 30
    _fake_cuda(
        monkeypatch, free = 12 * gb, total = 16 * gb, reserved = 2 * gb, allocated = gb, fraction = fraction
    )
    assert IL._free_device_bytes(0) == 13 * gb


def test_attach_refuses_layers_wider_than_int32_safe_width(monkeypatch):
    import torch

    monkeypatch.setattr(IL, "_INT32_SAFE_REDUCE", 2 * IL.GROUP)
    lin = torch.nn.Linear(4 * IL.GROUP, IL.GROUP, bias = False, dtype = torch.float16).requires_grad_(
        False
    )
    with pytest.raises(ValueError, match = "int32-safe"):
        IL.attach_int8_lora_base(lin, offload = False)
    assert "_unsloth_fp8_lora" not in lin.__dict__
