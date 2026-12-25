# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""unsloth/kernels/triton_launch.py launches a cached compiled Triton kernel directly. It must give
the same result as Triton's own launch for every specialization (alignment, integers equal to 1 or
divisible by 16), launch on the current stream, and step aside when a launch hook is registered."""

import pytest
import torch

from real_accelerator import (
    device_module,
    has_real_unsloth_accelerator,
    unsloth_device_type,
)  # tests/_shared, on sys.path via tests/conftest.py

triton = pytest.importorskip("triton")
import triton.language as tl

DEVICE = unsloth_device_type()

pytestmark = pytest.mark.skipif(
    not has_real_unsloth_accelerator(), reason = "needs a supported accelerator"
)

from unsloth.kernels import triton_launch


@triton.jit
def _axpy(x_ptr, y_ptr, out_ptr, n, scale, BLOCK: tl.constexpr, ADD: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(x_ptr + i, mask = m) * scale
    if ADD:
        v += tl.load(y_ptr + i, mask = m)
    tl.store(out_ptr + i, v, mask = m)


def _run(
    x,
    y,
    out,
    n,
    scale,
    add,
    block = 128,
):
    grid = (-(-n // block),)
    triton_launch.launch(
        _axpy,
        grid,
        (x, y, out, n, scale),
        3,
        dict(BLOCK = block, ADD = add),
        x.device.index,
        num_warps = 4,
    )
    return out


@pytest.fixture(autouse = True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(triton_launch, "_CACHE", {})
    monkeypatch.setattr(
        triton_launch,
        "_ENABLED",
        triton_launch._raw_stream is not None and torch.version.hip is None,
    )


@pytest.mark.parametrize("n", [1, 16, 17, 1000, 4096])
@pytest.mark.parametrize("offset", [0, 1, 4])
@pytest.mark.parametrize("add", [False, True])
def test_matches_reference_for_every_specialization(n, offset, add):
    base = torch.randn(n + 8, device = DEVICE)
    x = base[offset : offset + n]
    y = torch.randn(n, device = DEVICE)
    for scale in (1, 3, 16):
        # Reference: Triton's own launch of the same kernel (x * scale + y may be one FMA).
        ref = torch.empty(n, device = DEVICE)
        _axpy[(-(-n // 128),)](x, y, ref, n, scale, BLOCK = 128, ADD = add, num_warps = 4)
        for _ in range(3):
            out = _run(x, y, torch.empty(n, device = DEVICE), n, scale, add)
            torch.testing.assert_close(out, ref, rtol = 0, atol = 0)


def test_second_call_uses_the_cache_and_distinct_specializations_get_their_own_entry():
    if not triton_launch._ENABLED:
        pytest.skip("fast launch is CUDA only")
    x = torch.randn(64, device = DEVICE)
    compiled = _axpy[(1,)](x, x, torch.empty(64, device = DEVICE), 64, 2, BLOCK = 128, ADD = False)
    if not hasattr(compiled, "packed_metadata"):
        pytest.skip("this Triton returns no packed_metadata, so every launch takes its own path")
    _run(x, x, torch.empty(64, device = DEVICE), 64, 2, False)
    assert len(triton_launch._CACHE) == 1
    _run(x, x, torch.empty(64, device = DEVICE), 64, 2, False)
    assert len(triton_launch._CACHE) == 1
    _run(x[1:], x[1:], torch.empty(63, device = DEVICE), 63, 1, False)
    assert len(triton_launch._CACHE) == 2


def test_runs_on_the_current_stream():
    x = torch.randn(1 << 20, device = DEVICE)
    side = torch.Stream(DEVICE)
    for _ in range(2):
        out = torch.zeros_like(x)
        with side:
            sleep = getattr(device_module(), "_sleep", None)
            if sleep is not None:
                sleep(1_000_000)
            else:  # no spin kernel on this accelerator: keep the side stream busy with matmuls
                busy = torch.randn(2048, 2048, device = DEVICE)
                for _ in range(50):
                    busy = busy @ busy / 2048
            _run(x, x, out, x.numel(), 2, False)
        side.synchronize()
        torch.testing.assert_close(out, x * 2)


def test_registered_hook_keeps_tritons_own_launch(monkeypatch):
    knobs = getattr(triton, "knobs", None)
    if knobs is None or not hasattr(knobs.runtime.launch_enter_hook, "add"):
        pytest.skip("this Triton has no HookChain launch hooks")
    x = torch.randn(64, device = DEVICE)
    _run(x, x, torch.empty(64, device = DEVICE), 64, 2, False)
    seen = []
    hook = lambda metadata: seen.append(1)
    knobs.runtime.launch_enter_hook.add(hook)
    try:
        out = _run(x, x, torch.empty(64, device = DEVICE), 64, 2, False)
    finally:
        knobs.runtime.launch_enter_hook.remove(hook)
    torch.testing.assert_close(out, x * 2)
    assert seen, "a registered launch hook must still be called"


def test_relaunch_repeats_the_entry_and_yields_to_hooks(monkeypatch):
    x = torch.randn(64, device = DEVICE)
    grid = (1,)
    entry = triton_launch.launch(
        _axpy,
        grid,
        (x, x, torch.empty(64, device = DEVICE), 64, 2),
        3,
        dict(BLOCK = 128, ADD = False),
        x.device.index,
        num_warps = 4,
    )
    if entry is None:
        pytest.skip("no fast launch entry on this build")
    y = torch.randn(64, device = DEVICE)
    out = torch.empty(64, device = DEVICE)
    assert triton_launch.relaunch(entry, grid, x.device.index, (y, y, out, 64, 2))
    torch.testing.assert_close(out, y * 2)
    # A profiler hook must see every launch, so relaunch defers to Triton's path.
    monkeypatch.setattr(triton_launch, "_hooks_set", lambda: True)
    assert not triton_launch.relaunch(entry, grid, x.device.index, (y, y, out, 64, 2))
