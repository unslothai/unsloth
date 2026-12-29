# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pageable Vulkan offload is unslothai/stable-diffusion.cpp#106."""

from __future__ import annotations

import json

import pytest

from core.inference import sd_cpp_args
from core.inference.video_minimax_h3 import h3_native_memory_fit

GIB = 1024**3
Q4 = dict(dit_bytes = int(10.64 * GIB), te_bytes = int(16.97 * GIB), vae_bytes = int(5.41 * GIB))
AUTO = ("--offload-to-cpu", "--diffusion-fa", "--max-vram", "-1")
NEW_PIN = "master-982-0518b34-u44c0022"
PREVE_PIN = "master-982-0518b34-ub8ee94c"
PREVD_PIN = "master-982-0518b34-u22b601f"
PREVC_PIN = "master-982-0518b34-ucfeb012"
PREVM_PIN = "master-982-0518b34-udcf9aa9"
PREVN_PIN = "master-982-0518b34-ue027360"
PREV0_PIN = "master-982-0518b34-u0c69df2"
PREV_PIN = "master-982-0518b34-uf22ff38"
PREV2_PIN = "master-982-0518b34-u626b0cc"
PREV3_PIN = "master-982-0518b34-u9213d05"
PREV4_PIN = "master-982-0518b34-ub6ed0ee"
# First pin with #106; still allowlisted.
FIRST_PIN = "master-982-0518b34-u6bc0f39"
OLD_PIN = "master-982-0518b34-u9455ee1"


def _fit(
    mode,
    *,
    gtt,
    pageable,
    uma = True,
    host = 120 * GIB,
    swap = 0,
    spill = int(4.9 * GIB),
    flags = AUTO,
    mappable = False,
):
    return h3_native_memory_fit(
        flags,
        accelerator = "vulkan",
        memory_mode = mode,
        pinned_free_bytes = gtt,
        host_ram_bytes = host,
        host_swap_bytes = swap,
        device_spill_bytes = spill,
        reserve_pinned = uma,
        pageable_offload = pageable,
        mappable = mappable,
        env = {},
        **Q4,
    )


def test_a_pool_that_moves_the_encoder_to_the_cpu_on_an_old_pin_keeps_it_on_the_gpu_on_a_pageable_pin():
    # The old pin maps 4.9 + 10.64 + 16.97 + 5.41 = 37.9 GiB.
    old = _fit("auto", gtt = 24 * GIB, pageable = False)
    assert "--clip-on-cpu" in old.flags and "GTT" in old.note
    new = _fit("auto", gtt = 24 * GIB, pageable = True)
    assert new.refusal is None and new.note is None
    assert "--clip-on-cpu" not in new.flags


def test_a_pool_the_old_pin_refuses_runs_on_a_pageable_pin():
    old = _fit("auto", gtt = 17 * GIB, pageable = False)
    assert old.refusal and "GTT" in old.refusal
    new = _fit("auto", gtt = 17 * GIB, pageable = True)
    assert new.refusal is None
    assert "--clip-on-cpu" in new.flags
    assert _fit("balanced", gtt = 17 * GIB, pageable = True).refusal


def test_the_gfx1151_hold_that_main_refused_is_admitted_with_the_encoder_on_the_gpu():
    # GTT bytes from AMD CI gfx1151 run 46227758632.
    gtt, spill = 21815332864, int(5.09 * GIB)
    assert "GTT" in _fit("auto", gtt = gtt, spill = spill, pageable = False).refusal
    fit = _fit("auto", gtt = gtt, spill = spill, pageable = True)
    assert fit.refusal is None and fit.note is None and tuple(fit.flags) == AUTO


def test_pageable_charges_the_largest_module_not_the_sum():
    # max(4.9 + 10.64, 16.97, 5.41) = 16.97 GiB, plus the 1 GiB margin.
    assert _fit("balanced", gtt = 18 * GIB + GIB // 8, pageable = True).refusal is None
    assert _fit("balanced", gtt = 17 * GIB, pageable = True).refusal


def test_pageable_keeps_the_committed_max_vram_on_a_uma_device():
    old = _fit("auto", gtt = 60 * GIB, pageable = False)
    assert old.max_vram is not None and old.max_vram.startswith("-")
    new = _fit("auto", gtt = 60 * GIB, pageable = True)
    assert new.max_vram is None and tuple(new.flags) == AUTO


def test_pageable_on_a_discrete_card_charges_only_the_activation_spill():
    fit = _fit("balanced", gtt = 2 * GIB, pageable = True, uma = False, spill = 0)
    assert fit.refusal is None and tuple(fit.flags) == AUTO
    assert _fit("balanced", gtt = 4 * GIB, pageable = True, uma = False, spill = 5 * GIB).refusal
    assert _fit("balanced", gtt = 7 * GIB, pageable = True, uma = False, spill = 5 * GIB).refusal is None


def test_pageable_weights_count_against_ram_plus_swap():
    # 33.0 GiB of weights + 16.97 GiB GPU copy + 3 GiB overhead exceed 30 GiB RAM.
    assert _fit("auto", gtt = 60 * GIB, pageable = True, host = 30 * GIB).refusal
    fit = _fit("auto", gtt = 60 * GIB, pageable = True, host = 30 * GIB, swap = 40 * GIB)
    assert fit.refusal is None


@pytest.mark.parametrize("mode", ["auto", "balanced"])
def test_a_radeon_in_a_32_gb_pc_reads_the_weights_from_disk(mode):
    card = dict(gtt = 15 * GIB, uma = False, host = 28 * GIB, spill = 0)
    assert "swap" in _fit(mode, pageable = True, **card).refusal
    fit = _fit(mode, pageable = True, mappable = True, **card)
    assert fit.refusal is None and fit.flags == AUTO + ("--mmap",) and "disk" in fit.notice
    # A build pinning its Vulkan weights cannot leave them in the file.
    assert _fit(mode, pageable = False, mappable = True, **card).refusal
    room = dict(card, host = 40 * GIB)
    assert _fit(mode, pageable = True, mappable = True, **room).flags == AUTO


def test_what_a_radeon_cannot_leave_in_the_file_still_needs_ram():
    card = dict(pageable = True, mappable = True, uma = False)
    # 3 GiB overhead and 5 GiB activations the card cannot hold.
    assert _fit("auto", gtt = 15 * GIB, host = 7 * GIB, spill = 5 * GIB, **card).refusal
    assert _fit("auto", gtt = 15 * GIB, host = 9 * GIB, spill = 5 * GIB, **card).refusal is None
    assert _fit("auto", gtt = 5 * GIB, host = 28 * GIB, spill = 5 * GIB, **card).refusal
    low = AUTO + ("--clip-on-cpu",)
    refused = _fit("low_vram", gtt = 15 * GIB, host = 16 * GIB, spill = 0, flags = low, **card)
    assert "Memory mode to Auto, which reads" in refused.refusal


SHARED = dict(pageable = True, mappable = True, uma = True, spill = int(5.4 * GIB))


@pytest.mark.parametrize("mode", ["auto", "balanced"])
@pytest.mark.parametrize("host, gtt", [(28, 15), (20, 12), (28, None), (45, 24)])
def test_a_radeon_that_shares_the_ram_reads_the_weights_from_the_disk(mode, host, gtt):
    room = dict(SHARED, host = host * GIB, gtt = gtt and gtt * GIB)
    fit = _fit(mode, **room)
    assert fit.refusal is None and "disk" in fit.notice
    # Its working copy is RAM too, so the launch caps it.
    assert fit.flags == AUTO[:-1] + ("6.00", "--mmap") and fit.max_vram == "6.00"
    # An engine that pins its weights, or one that may not map them, still needs RAM for all.
    assert _fit(mode, **{**room, "host": 28 * GIB, "gtt": 15 * GIB, "pageable": False}).refusal
    assert _fit(mode, **{**room, "host": 28 * GIB, "mappable": False}).refusal


def test_a_radeon_that_shares_the_ram_with_room_keeps_its_flags():
    fit = _fit("auto", **SHARED, host = 60 * GIB, gtt = 40 * GIB)
    assert fit.flags == AUTO and fit.max_vram is None and fit.notice is None


def test_the_shared_card_part_is_counted_in_ram():
    room = dict(SHARED, gtt = 15 * GIB)
    assert _fit("auto", **room, host = 9 * GIB).refusal is None
    refused = _fit("auto", **room, host = 8 * GIB).refusal
    assert "9.0 GiB" in refused and "8.0 GiB is available" in refused
    # The pool the GPU may map, and an unreadable use of it.
    assert _fit("auto", **dict(room, gtt = 6 * GIB), host = 28 * GIB).refusal
    # Low VRAM loads the encoder into RAM beside it.
    low = AUTO + ("--clip-on-cpu",)
    assert _fit("low_vram", **room, flags = low, host = 27 * GIB).refusal is None
    refused = _fit("low_vram", **room, flags = low, host = 20 * GIB).refusal
    assert "Memory mode to Auto, which reads" in refused


def test_a_larger_clip_gets_a_larger_share_of_the_shared_ram():
    from core.inference import video_minimax_h3 as h3

    def share(compute, vram_free = 0):
        fit = h3_native_memory_fit(
            AUTO,
            accelerator = "vulkan",
            memory_mode = "auto",
            pinned_free_bytes = 15 * GIB,
            host_ram_bytes = 12 * GIB,
            device_spill_bytes = max(compute - vram_free, 0),
            compute_bytes = compute,
            reserve_pinned = True,
            pageable_offload = True,
            mappable = True,
            env = {},
            **Q4,
        )
        return fit.refusal is None and float(fit.max_vram)

    small = h3.h3_native_compute_bytes(864, 480, 124)
    assert share(small) == 6.0
    assert share(8 * GIB) == 8.6
    assert share(9 * GIB) is False
    # What the BIOS set aside for the GPU is not RAM.
    assert share(9 * GIB, vram_free = 4 * GIB) == 9.6


def test_a_mapped_server_on_shared_ram_is_reused_up_to_its_clip_size():
    from types import SimpleNamespace

    from core.inference import video as v

    inputs = SimpleNamespace(check_gtt = True, pageable_offload = True, uma = True)
    mapped, loaded = AUTO[:-1] + ("6.00", "--mmap"), AUTO
    slot = SimpleNamespace(h3_admitted_launch = (mapped, 5 * GIB))
    assert v._h3_server_admits(slot, inputs, mapped, 5 * GIB)
    assert not v._h3_server_admits(slot, inputs, mapped, 9 * GIB)
    assert v._h3_server_admits(slot, inputs, loaded, 9 * GIB)


def test_the_pageable_flag_is_ignored_off_vulkan():
    fit = h3_native_memory_fit(
        AUTO,
        accelerator = "cuda",
        memory_mode = "auto",
        pinned_free_bytes = None,
        host_ram_bytes = 120 * GIB,
        pageable_offload = True,
        env = {},
        **Q4,
    )
    assert tuple(fit.flags) == AUTO and fit.refusal is None


def _install(tmp_path, tag):
    d = tmp_path / tag
    d.mkdir()
    (d / sd_cpp_args._INSTALL_RECORD).write_text(json.dumps({"tag": tag}), encoding = "utf-8")
    binary = d / "sd-cli"
    binary.write_text("", encoding = "utf-8")
    return str(binary)


@pytest.fixture(autouse = True)
def _clear_tag_cache():
    sd_cpp_args._installed_sd_cpp_tag.cache_clear()
    yield
    sd_cpp_args._installed_sd_cpp_tag.cache_clear()


def test_prebuilts_since_the_change_are_pageable(tmp_path):
    vulkan_pageable_offload = sd_cpp_args.vulkan_pageable_offload
    assert vulkan_pageable_offload(_install(tmp_path, NEW_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREVE_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREVD_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREVC_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREVM_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREVN_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREV0_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREV_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREV2_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREV3_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, PREV4_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, FIRST_PIN)) is True
    assert vulkan_pageable_offload(_install(tmp_path, OLD_PIN)) is False
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "sd-cli").write_text("", encoding = "utf-8")
    assert vulkan_pageable_offload(str(bare / "sd-cli")) is False
    assert vulkan_pageable_offload(None) is False


def test_live_fit_passes_the_pageable_flag(monkeypatch):
    from core.inference import video_minimax_h3
    from core.inference.video_minimax_h3 import H3NativeFitInputs, h3_native_live_fit

    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *a, **k: (24 * GIB, True))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_free_bytes", lambda *a, **k: GIB // 2)
    monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (120 * GIB, 0))

    def inputs(pageable):
        return H3NativeFitInputs(
            base_flags = AUTO,
            accelerator = "vulkan",
            check_gtt = True,
            gtt_pci_slot = None,
            dit_bytes = Q4["dit_bytes"],
            te_bytes = Q4["te_bytes"],
            vae_bytes = Q4["vae_bytes"],
            device_name = "Vulkan0",
            uma = True,
            pageable_offload = pageable,
        )

    compute = int(5.4 * GIB)
    assert "--clip-on-cpu" in h3_native_live_fit(inputs(False), "auto", compute).flags
    fit = h3_native_live_fit(inputs(True), "auto", compute)
    assert fit.refusal is None and "--clip-on-cpu" not in fit.flags and fit.max_vram is None


def _discrete_inputs(pageable):
    from core.inference.video_minimax_h3 import H3NativeFitInputs
    return H3NativeFitInputs(
        base_flags = AUTO,
        accelerator = "vulkan",
        check_gtt = True,
        gtt_pci_slot = "0000:03:00.0",
        dit_bytes = Q4["dit_bytes"],
        te_bytes = Q4["te_bytes"],
        vae_bytes = Q4["vae_bytes"],
        device_name = "Vulkan0",
        uma = False,
        pageable_offload = pageable,
    )


def test_live_fit_charges_the_activation_spill_on_a_discrete_pageable_card(monkeypatch):
    # 5 GiB of compute with 1 GiB of VRAM free spills 4 GiB to GTT.
    from core.inference import video_minimax_h3
    from core.inference.video_minimax_h3 import h3_native_live_fit

    reads = []

    def vram(*a, **k):
        reads.append(a)
        return GIB

    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *a, **k: (2 * GIB, True))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_free_bytes", vram)
    monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (120 * GIB, 0))

    fit = h3_native_live_fit(_discrete_inputs(True), "balanced", 5 * GIB)
    assert reads, "the discrete pageable fit never read free VRAM"
    assert fit.refusal
    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *a, **k: (7 * GIB, True))
    assert h3_native_live_fit(_discrete_inputs(True), "balanced", 5 * GIB).refusal is None
    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *a, **k: (2 * GIB, True))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_free_bytes", lambda *a, **k: 8 * GIB)
    assert h3_native_live_fit(_discrete_inputs(True), "balanced", 5 * GIB).refusal is None


def test_live_fit_discrete_unreadable_vram_charges_no_spill(monkeypatch):
    from core.inference import video_minimax_h3
    from core.inference.video_minimax_h3 import h3_native_live_fit

    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *a, **k: (2 * GIB, True))
    monkeypatch.setattr(video_minimax_h3, "amdgpu_vram_free_bytes", lambda *a, **k: None)
    monkeypatch.setattr(video_minimax_h3, "h3_native_host_budgets", lambda: (120 * GIB, 0))
    assert h3_native_live_fit(_discrete_inputs(True), "balanced", 5 * GIB).refusal is None
