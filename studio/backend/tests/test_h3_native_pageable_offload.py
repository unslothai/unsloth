# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 native memory fit on an sd.cpp build that keeps Vulkan-offloaded weights in pageable RAM
(unslothai/stable-diffusion.cpp#106): GTT is charged for what the GPU holds at once, not for every offloaded weight."""

from __future__ import annotations

import json

import pytest

from core.inference import sd_cpp_args
from core.inference.video_minimax_h3 import h3_native_memory_fit

GIB = 1024**3
# The published unsloth/MiniMax-H3-GGUF sizes: Q4_K denoiser, Q4_K_M encoder, video + audio VAE.
Q4 = dict(dit_bytes = int(10.64 * GIB), te_bytes = int(16.97 * GIB), vae_bytes = int(5.41 * GIB))
AUTO = ("--offload-to-cpu", "--diffusion-fa", "--max-vram", "-1")
NEW_PIN = "master-982-0518b34-u8eda82b"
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
# The first pin carrying #106; it stays allowlisted.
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
        env = {},
        **Q4,
    )


def test_a_pool_that_moves_the_encoder_to_the_cpu_on_an_old_pin_keeps_it_on_the_gpu_on_a_pageable_pin():
    # 24 GiB free: the old pin maps 4.9 + 10.64 + 16.97 + 5.41 = 37.9 GiB, so Auto moves the encoder to the CPU.
    old = _fit("auto", gtt = 24 * GIB, pageable = False)
    assert "--clip-on-cpu" in old.flags and "GTT" in old.note
    new = _fit("auto", gtt = 24 * GIB, pageable = True)
    assert new.refusal is None and new.note is None
    assert "--clip-on-cpu" not in new.flags


def test_a_pool_the_old_pin_refuses_runs_on_a_pageable_pin():
    # 17 GiB free: even with the encoder on the CPU the old pin maps 4.9 + 10.64 + 5.41 = 21.0 GiB.
    old = _fit("auto", gtt = 17 * GIB, pageable = False)
    assert old.refusal and "GTT" in old.refusal
    new = _fit("auto", gtt = 17 * GIB, pageable = True)
    assert new.refusal is None
    # The 16.97 GiB encoder alone does not fit 16 GiB, the denoiser and its activations (15.5 GiB) do: Auto runs the
    # encoder on the CPU, an explicit mode is refused.
    assert "--clip-on-cpu" in new.flags
    assert _fit("balanced", gtt = 17 * GIB, pageable = True).refusal


def test_the_gfx1151_hold_that_main_refused_is_admitted_with_the_encoder_on_the_gpu():
    # AMD CI gfx1151 run 46227758632: 21815332864 bytes GTT free under a hold. The old pin (21.1 GiB) failed; the
    # new pin peaked at 15.75 GiB GTT, under the 16.97 GiB charged.
    gtt, spill = 21815332864, int(5.09 * GIB)
    assert "GTT" in _fit("auto", gtt = gtt, spill = spill, pageable = False).refusal
    fit = _fit("auto", gtt = gtt, spill = spill, pageable = True)
    assert fit.refusal is None and fit.note is None and tuple(fit.flags) == AUTO


def test_pageable_charges_the_largest_module_not_the_sum():
    # max(4.9 + 10.64, 16.97, 5.41) = 16.97 GiB, plus the 1 GiB margin: 18 GiB free is the edge.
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
    # Activations VRAM cannot hold still come from GTT on a discrete card.
    assert _fit("balanced", gtt = 4 * GIB, pageable = True, uma = False, spill = 5 * GIB).refusal
    assert _fit("balanced", gtt = 7 * GIB, pageable = True, uma = False, spill = 5 * GIB).refusal is None


def test_pageable_weights_count_against_ram_plus_swap():
    # 30 GiB RAM: 33.0 GiB of weights + the 16.97 GiB GPU copy + 3 GiB overhead need swap.
    assert _fit("auto", gtt = 60 * GIB, pageable = True, host = 30 * GIB).refusal
    fit = _fit("auto", gtt = 60 * GIB, pageable = True, host = 30 * GIB, swap = 40 * GIB)
    assert fit.refusal is None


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
    # 5 GiB of compute on a discrete card with 1 GiB of VRAM free spills 4 GiB to GTT; 2 GiB of GTT cannot take it.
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
    # Enough GTT for the 4 GiB spill plus the margin admits it.
    monkeypatch.setattr(video_minimax_h3, "amdgpu_gtt_reading", lambda *a, **k: (7 * GIB, True))
    assert h3_native_live_fit(_discrete_inputs(True), "balanced", 5 * GIB).refusal is None
    # Activations that fit in free VRAM charge nothing.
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
