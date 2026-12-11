# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bitsandbytes AdEMAMix under FSDP2's local-shard optimizer (fsdp2_bnb_optim), on the CPU kernels:

* the absmax1 layout of saved 8-bit state follows the kernel of the device it steps on, not the data: a CPU
  (row layout) state whose slow EMA's last block is zero while the fast EMA's is not exports and resumes exactly;
* the CUDA and XPU (Triton) kernels share the flat layout, so XPU gets the same float32 fallback for ragged shards;
* paged AdEMAMix steps CPU shards of 100,000+ elements (its double buffer is not paged on the CPU);
* the FSDP2 planner prices the float32 fallback of ragged AdEMAMix 8-bit shards as allocated."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402

bnb = pytest.importorskip("bitsandbytes")

_N = 4097
_BETAS = (0.5, 0.875, 0.75)


def _bo():
    _load_native()
    import unsloth.models.fsdp2_bnb_optim as bo

    if not bo.bnb_steps_cpu_tensors():
        pytest.skip("this bitsandbytes cannot step CPU tensors")
    return bo


def _grad(tail):
    grad = torch.ones(_N)
    grad[-1] = tail
    return grad


def _cancelled_slow_tail(localize):
    # Two steps whose last element's slow EMA cancels to zero (0.75 * 0.25 + 0.25 * -0.75) while its fast EMA does
    # not: the slow EMA's last absmax slot is zero and the fast one's is not, as the flat layout would leave them.
    bo = _bo()
    p = torch.nn.Parameter(torch.zeros(_N))
    opt = bnb.optim.AdEMAMix8bit([p], lr = 1e-3, betas = _BETAS, min_8bit_size = 0)
    if localize:
        assert bo.localize_bnb_optimizer(opt)
    for tail in (1.0, -0.75):
        p.grad = _grad(tail)
        opt.step()
    raw = opt.state[p]
    assert raw["state1"].dtype == torch.uint8
    absmax = raw["absmax1"]
    assert absmax[1, -1] == 0 and absmax[0, -1] != 0, absmax[:, -1]
    rows = raw["qmap1"][raw["state1"].long()] * absmax.repeat_interleave(256, dim = 1)[:, :_N]
    return bo, p, opt, rows


def test_cpu_state_with_zero_slow_tail_dequantizes_by_rows():
    bo, p, opt, rows = _cancelled_slow_tail(localize = False)
    assert torch.equal(bo._dequantize(opt.state[p], "state1", "cpu"), rows)


def test_positional_cpu_checkpoint_with_zero_slow_tail_reads_by_rows():
    bo, p, opt, rows = _cancelled_slow_tail(localize = False)
    from unsloth.models.portable_resume import _normalize_entry

    entry = _normalize_entry(dict(opt.state[p]), adam = False, stepped_on = torch.device("cpu"))
    assert torch.equal(entry["state1"], rows)


def test_localized_cpu_save_and_resume_with_zero_slow_tail_is_exact():
    bo, p, opt, rows = _cancelled_slow_tail(localize = True)
    saved = opt.state_dict()
    assert torch.equal(saved["state"][0]["state1"], rows)
    q = torch.nn.Parameter(p.detach().clone())
    resumed = bnb.optim.AdEMAMix8bit([q], lr = 1e-3, betas = _BETAS, min_8bit_size = 0)
    assert bo.localize_bnb_optimizer(resumed)
    resumed.load_state_dict(saved)
    for param, optimizer in ((p, opt), (q, resumed)):
        param.grad = torch.ones(_N)
        optimizer.step()
    assert torch.equal(p, q), (p - q).abs().max().item()


def test_xpu_kernel_layout_is_flat_like_cuda():
    # bitsandbytes' Triton kernel (registered for XPU) places the second EMA's absmax at slot n // 256 + i, as the
    # CUDA kernel: XPU takes the same flat-layout handling (float32 fallback for ragged shards).
    bo = _bo()
    bo._ademamix_flat_absmax.cache_clear()
    try:
        assert bo._ademamix_flat_absmax("cpu") is False
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            assert bo._ademamix_flat_absmax("xpu") is True
        blocks = -(-_N // 256)
        assert bo._ademamix_second_offset(_N, blocks, "xpu") == _N // 256
        assert bo._ademamix_second_offset(_N, blocks, "cpu") == blocks
    finally:
        bo._ademamix_flat_absmax.cache_clear()


@pytest.mark.parametrize("cls_name", ["PagedAdEMAMix8bit", "PagedAdEMAMix"])
def test_paged_ademamix_steps_large_cpu_shards(cls_name):
    bo = _bo()
    n = 100_000
    p = torch.nn.Parameter(torch.zeros(n))
    opt = getattr(bnb.optim, cls_name)([p], lr = 1e-3)
    assert bo.localize_bnb_optimizer(opt)
    p.grad = torch.ones(n)
    opt.step()
    assert opt.state[p]["state1"].shape == (2, n)
    assert torch.isfinite(p).all() and (p != 0).all()


@pytest.mark.parametrize("device", ["cuda", "xpu", "cpu"])
def test_planner_prices_ragged_ademamix_8bit_fallback(device, monkeypatch):
    bo = _bo()
    from unsloth.models import fsdp2_perf

    net = torch.nn.Linear(_N, 1, bias = False)
    weight = net.weight
    price = fsdp2_perf.optimizer_state_bytes(net, "ademamix_8bit", device = device)
    flat = device != "cpu"
    # the optimizer, its kernel layout set as on `device`, stepped on the CPU
    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: flat)
    opt = bnb.optim.AdEMAMix8bit([weight], lr = 1e-3)
    assert bo.localize_bnb_optimizer(opt)
    weight.grad = torch.ones_like(weight)
    opt.step()
    raw = opt.state[weight]
    allocated = sum(raw[k].nbytes for k in ("state1", "state2", "absmax1", "absmax2") if k in raw)
    assert raw["state1"].dtype == (torch.float32 if flat else torch.uint8)
    assert round(price(weight) * weight.numel()) == allocated
