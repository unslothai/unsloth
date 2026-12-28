# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Launches must fit 1024 threads per block."""

import contextlib
import types

import pytest
import torch

from real_accelerator import has_real_accelerator, has_real_cuda

if has_real_accelerator() and not has_real_cuda():
    pytest.skip("kernel imports require CUDA, ROCm or the CPU test shim", allow_module_level = True)

from unsloth.kernels import cross_entropy_loss as ce_mod
from unsloth.kernels import utils as utils_mod
from unsloth.kernels.utils import MAX_FUSED_SIZE


def _fake_targets(monkeypatch, hip, warp_sizes):
    current = 0
    probes = []

    @contextlib.contextmanager
    def device(index):
        nonlocal current
        previous, current = current, index
        try:
            yield
        finally:
            current = previous

    def get_current_target():
        probes.append(current)
        size = warp_sizes[current]
        if size is None:
            raise RuntimeError("target unavailable")
        return types.SimpleNamespace(arch = "gfx942" if size == 64 else "gfx1151", warp_size = size)

    driver = types.SimpleNamespace(
        active = types.SimpleNamespace(get_current_target = get_current_target)
    )
    monkeypatch.setattr(utils_mod, "is_hip", lambda: hip)
    monkeypatch.setattr(
        utils_mod, "triton", types.SimpleNamespace(runtime = types.SimpleNamespace(driver = driver))
    )
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    return probes


@pytest.fixture
def clear_warp_cache():
    utils_mod.max_num_warps.cache_clear()
    ce_mod._chunked_forward_config_at.cache_clear()
    yield
    utils_mod.max_num_warps.cache_clear()
    ce_mod._chunked_forward_config_at.cache_clear()


@pytest.mark.parametrize(
    "hip, warp_size, expected",
    [(False, None, 32), (True, 64, 16), (True, 32, 32), (True, None, 16)],
)
def test_max_num_warps_is_1024_threads_over_the_warp_size(
    hip, warp_size, expected, monkeypatch, clear_warp_cache
):
    probes = _fake_targets(monkeypatch, hip, [warp_size])
    assert utils_mod.max_num_warps() == expected
    assert utils_mod.is_cdna() == (hip and warp_size == 64)
    assert probes == ([0] if hip else [])


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("vocab", [65537, 128256, 262144])
def test_mixed_wave_sizes(order, vocab, monkeypatch, clear_warp_cache):
    probes = _fake_targets(monkeypatch, True, [32, 64])
    monkeypatch.setattr(torch.version, "hip", "6.3")
    configs = [ce_mod._chunked_forward_config(torch.device("cuda", i), vocab) for i in order]
    assert configs == [(MAX_FUSED_SIZE, (32, 16)[i]) for i in order]
    for i in order:
        device = torch.device("cuda", i)
        expected = (32, 16)[i]
        assert utils_mod.is_cdna(device) == (i == 1)
        assert utils_mod.max_num_warps(str(device)) == expected
        with torch.cuda.device(i):
            assert utils_mod.max_num_warps() == expected
            assert utils_mod.max_num_warps(torch.device("cuda")) == expected
        assert torch.cuda.current_device() == 0
    assert probes == list(order)


def test_mixed_targets_in_one_graph(monkeypatch, clear_warp_cache):
    probes = _fake_targets(monkeypatch, True, [32, 64])

    @torch.compile(backend = "eager", fullgraph = True)
    def limits(x):
        cdna, limit = ce_mod._hip_warp_settings_at(1)
        return x + utils_mod.max_num_warps(0), x + limit, x + int(cdna)

    assert limits(torch.tensor(0)) == (32, 16, 1)
    traced = len(probes)
    assert limits(torch.tensor(1)) == (33, 17, 2)
    assert len(probes) == traced


@pytest.mark.skipif(not has_real_cuda(), reason = "requires CUDA or ROCm")
@pytest.mark.parametrize("vocab", [40000, 128256, 262144])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_loss_and_grads_match_torch(vocab, dtype):
    rows = 16
    generator = torch.Generator(device = "cuda").manual_seed(vocab)
    logits = (torch.randn(rows, vocab, device = "cuda", generator = generator) * 3).to(dtype)
    labels = torch.randint(0, vocab, (rows,), device = "cuda", generator = generator)
    labels[::5] = -100
    labels[1:3] = torch.tensor([0, vocab - 1], device = "cuda")
    logits.requires_grad_(True)
    loss = ce_mod.fast_cross_entropy_loss(logits.view(1, rows, vocab), labels.view(1, rows))
    loss.backward()

    reference = logits.detach().float().requires_grad_(True)
    expected = torch.nn.functional.cross_entropy(reference, labels, ignore_index = -100)
    expected.backward()
    torch.testing.assert_close(loss.detach().float(), expected.detach(), rtol = 1e-4, atol = 1e-4)
    torch.testing.assert_close(logits.grad.float(), reference.grad, rtol = 2e-2, atol = 2e-3)
