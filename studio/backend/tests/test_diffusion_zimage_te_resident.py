# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A fresh bf16 Z-Image-Turbo load on a 24 GB card keeps part of its 7.3 GiB Qwen3 text encoder resident beside the
resident transformer instead of streaming all of it from host RAM for every new prompt. Sizes from the Colab L4
load's own logged estimates. 16 GB cards, larger DiTs and the other tiers keep today's placement. CPU only."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm  # noqa: E402

# Tongyi-MAI/Z-Image-Turbo bf16: loaded sizes (Qwen3 encoder runs 35/36 layers)
ZIMAGE_LOADED = {
    "transformer": (11735, "dit"),
    "text_encoder": (7481, "text_encoder"),
    "vae": (160, "other"),
}
# the flat plan's dense estimates, as the L4 load logged them
FLAT = dict(
    model_dense_mib = 19571,
    companion_dense_mib = 7820,
    text_encoder_dense_mib = 7629,
    runtime_headroom_mib = 6963,
)
CARDS = {
    # name: (safe budget MiB, total MiB)
    "L4": (20321, 22563),
    "4090": (21666, 24564),
    "16GB": (13300, 16380),
}
ENVS = (
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION",
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_DENSE",
    "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT",
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16",
    "UNSLOTH_DIFFUSION_TE_RESIDENT_ROOM",
)
SEED_HEADROOM = 3072  # 2666 x 1.15 -> 3066, rounded up to 256 MiB


@pytest.fixture
def store(tmp_path, monkeypatch):
    import core.inference.diffusion_measured_peaks as mp

    for name in ENVS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(mp.LEARNED_PEAKS_FILE_ENV, str(tmp_path / "peaks.json"))
    monkeypatch.delenv(mp.LEARNED_PEAKS_ENV, raising = False)
    mp._cache.update(path = None, mtime = None, data = None)
    monkeypatch.setattr(mp, "current_device_name", lambda: "NVIDIA L4", raising = False)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(ZIMAGE_LOADED))
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: False)
    monkeypatch.setattr(dm, "denoiser_quant_label", lambda pipe: "dense:bfloat16")
    monkeypatch.setattr(dm, "_free_reading_untrusted", lambda: False, raising = False)
    return mp


def _pipe(measured_target = True):
    return types.SimpleNamespace(
        transformer = types.SimpleNamespace(dtype = torch.bfloat16),
        _unsloth_dense_tier_seeds = measured_target,
    )


def _memory(card):
    budget, total = CARDS[card]
    return dm.DeviceMemory("cuda", "cuda", "discrete_vram", budget + 2048, total)


def _flat_plan(card, monkeypatch):
    """The real planner on this card with the family's calibrated activation, as the Z-Image load runs it."""
    budget, _ = CARDS[card]
    monkeypatch.setattr(dm, "_safe_device_budget_mib", lambda memory: budget)
    target = types.SimpleNamespace(supports_model_cpu_offload = True, backend = "cuda")
    return dm.plan_diffusion_memory(
        target = target,
        device_memory = _memory(card),
        base_overhead_mib = 2048,
        calibrated_activation = dm.calibrated_image_activation("z-image"),
        **FLAT,
    )


def _refine(
    plan,
    pipe = None,
    speed = "default",
    family = "z-image",
):
    return dm.refine_plan_from_loaded_weights(
        pipe or _pipe(), plan, family = family, speed_mode = speed
    )


def _flat_te(card):
    """The encoder room inside the safe budget (weights + seeded peak + base overhead)."""
    return CARDS[card][0] - 11735 - 160 - SEED_HEADROOM - 2048


def _wide_te(card):
    """The wider room torchao denoisers get: free less the 10% resident slack, the seeded peak and the weights."""
    budget, total = CARDS[card]
    return min(7481, budget + 2048 - max(1024, total // 10) - 160 - SEED_HEADROOM - 11735)


@pytest.mark.parametrize("card", ["L4", "4090"])
def test_a_fresh_24gb_load_keeps_part_of_the_text_encoder_resident(store, monkeypatch, card):
    flat = _flat_plan(card, monkeypatch)
    # the measured activations keep the transformer resident and stream the encoders
    assert flat.offload_policy == dm.OFFLOAD_GROUP
    assert flat.stream_text_encoders and not flat.stream_transformer
    fresh = _refine(flat)
    assert fresh.estimates["measured_runtime_headroom_mib"] == SEED_HEADROOM
    assert fresh.estimates["measured_dense_bf16"] is True
    assert fresh.offload_policy == dm.OFFLOAD_GROUP and not fresh.stream_transformer
    assert fresh.resident_text_encoder_mib == _wide_te(card)
    assert fresh.estimates["flat_resident_text_encoder_mib"] == _flat_te(card)
    # weights + seeded peak + the 10% slack stay inside free memory
    budget, total = CARDS[card]
    assert (
        11735 + fresh.resident_text_encoder_mib + 160 + SEED_HEADROOM + total // 10 <= budget + 2048
    )


def test_the_l4_keeps_over_two_thirds_of_the_encoder(store, monkeypatch):
    fresh = _refine(_flat_plan("L4", monkeypatch))
    assert fresh.resident_text_encoder_mib == 5146
    assert fresh.resident_text_encoder_mib * 3 > 7481 * 2


def test_the_wide_room_switch_keeps_the_flat_room(store, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_TE_RESIDENT_ROOM", "0")
    fresh = _refine(_flat_plan("L4", monkeypatch))
    assert fresh.resident_text_encoder_mib == _flat_te("L4") == 3306
    assert 11735 + 3306 + 160 + SEED_HEADROOM + 2048 <= CARDS["L4"][0]


def test_only_z_image_takes_the_wide_room_among_dense_bf16_families():
    assert dm._DENSE_BF16_WIDE_TE_FAMILIES == frozenset({"z-image"})


def test_a_16gb_card_keeps_its_placement(store, monkeypatch):
    flat = _flat_plan("16GB", monkeypatch)
    assert flat.stream_transformer
    assert _refine(flat) is flat


def test_the_bf16_kill_switch_restores_the_streamed_encoder(store, monkeypatch):
    flat = _flat_plan("L4", monkeypatch)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16", "0")
    assert _refine(flat) is flat


@pytest.mark.parametrize("speed", ["off", "max", "unknown"])
def test_unmeasured_tiers_stay_learned_only(store, monkeypatch, speed):
    flat = _flat_plan("L4", monkeypatch)
    assert _refine(flat, speed = speed) is flat


def test_other_targets_larger_dits_and_other_families_stay_learned_only(store, monkeypatch):
    flat = _flat_plan("L4", monkeypatch)
    assert _refine(flat, pipe = _pipe(measured_target = False)) is flat
    assert _refine(flat, family = "flux.3-klein") is flat
    monkeypatch.setattr(
        dm, "_loaded_component_mib", lambda pipe: {**ZIMAGE_LOADED, "transformer": (12500, "dit")}
    )
    assert _refine(flat) is flat


def test_zimage_tier_seed_value_and_request_scaling(store):
    m = dm.measured_image_runtime_mib
    kw = dict(dense_transformer_mib = 11735, dense_bf16 = True, dense_tier_seeds = True)
    assert m("z-image", "default", **kw) == SEED_HEADROOM
    # a 2048^2 request: 4 x 2666 x 1.15 = 12263.6 -> 12288, so the request guard re-streams the resident encoder
    assert m("z-image", "default", width = 2048, height = 2048, **kw) == 12288
    assert m("z-image", "max", **kw) is None
    assert m("z-image", "default", dense_transformer_mib = 11735, dense_bf16 = True) is None
    assert dm.dense_bf16_seeded("z-image", "default", transformer_resident = True)
    assert not dm.dense_bf16_seeded("z-image", "default", transformer_resident = False)


def test_a_learned_peak_on_a_larger_dit_keeps_the_flat_room(store, monkeypatch):
    flat = _flat_plan("L4", monkeypatch)
    monkeypatch.setattr(
        dm, "_loaded_component_mib", lambda pipe: {**ZIMAGE_LOADED, "transformer": (12500, "dit")}
    )
    monkeypatch.setattr(dm, "measured_image_runtime_mib", lambda *a, **k: 2560)
    refined = _refine(flat)
    assert refined.estimates["measured_runtime_headroom_mib"] == 2560
    assert "flat_resident_text_encoder_mib" not in refined.estimates
