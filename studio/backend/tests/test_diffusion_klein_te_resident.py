# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A fresh bf16 FLUX.2 klein 4B load on a 24 GB card keeps its text encoder resident beside the resident transformer
instead of streaming it from host RAM for every new prompt. Sizes from the load's own logged estimates (RTX 4090 and
Colab L4). 16 GB cards, the 9B and the other tiers keep today's placement. CPU only."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm  # noqa: E402

# unsloth/FLUX.2-klein-4B bf16: loaded sizes (Qwen3 encoder runs 27/36 layers, lm_head dropped)
KLEIN_LOADED = {
    "transformer": (7393, "dit"),
    "text_encoder": (5941, "text_encoder"),
    "vae": (160, "other"),
}
# the flat plan's dense estimates, as the 4090 load logged them
FLAT = dict(model_dense_mib = 15258, companion_dense_mib = 7820, text_encoder_dense_mib = 7629)
CARDS = {
    # name: (safe budget MiB, total MiB)
    "4090": (21666, 24564),
    "L4": (20321, 22563),
    "16GB": (13300, 16380),
}
ENVS = (
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION",
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_DENSE",
    "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT",
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16",
    "UNSLOTH_DIFFUSION_TE_RESIDENT_ROOM",
)
SEED_HEADROOM = 3072  # 2560 x 1.15 -> 2944, rounded up to 256 MiB


@pytest.fixture
def store(tmp_path, monkeypatch):
    import core.inference.diffusion_measured_peaks as mp

    for name in ENVS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(mp.LEARNED_PEAKS_FILE_ENV, str(tmp_path / "peaks.json"))
    monkeypatch.delenv(mp.LEARNED_PEAKS_ENV, raising = False)
    mp._cache.update(path = None, mtime = None, data = None)
    monkeypatch.setattr(mp, "current_device_name", lambda: "NVIDIA L4", raising = False)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(KLEIN_LOADED))
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: False)
    monkeypatch.setattr(dm, "denoiser_quant_label", lambda pipe: "dense:bfloat16")
    return mp


def _pipe(measured_target = True):
    return types.SimpleNamespace(
        transformer = types.SimpleNamespace(dtype = torch.bfloat16),
        _unsloth_dense_tier_seeds = measured_target,
    )


def _memory(card):
    budget, total = CARDS[card]
    return dm.DeviceMemory("cuda", "cuda", "discrete_vram", budget + 2000, total)


def _flat_plan(card, monkeypatch):
    """The real flat planner on this card, with the flat 8 GiB activation guess the klein load logged."""
    budget, _ = CARDS[card]
    monkeypatch.setattr(dm, "_safe_device_budget_mib", lambda memory: budget)
    target = types.SimpleNamespace(supports_model_cpu_offload = True, backend = "cuda")
    return dm.plan_diffusion_memory(
        target = target,
        device_memory = _memory(card),
        runtime_headroom_mib = 8192,
        base_overhead_mib = 2048,
        **FLAT,
    )


def _refine(
    plan,
    pipe = None,
    speed = "default",
    family = "flux.2-klein",
):
    return dm.refine_plan_from_loaded_weights(
        pipe or _pipe(), plan, family = family, speed_mode = speed
    )


@pytest.mark.parametrize("card", ["4090", "L4"])
def test_a_fresh_24gb_load_keeps_the_whole_text_encoder_resident(store, monkeypatch, card):
    flat = _flat_plan(card, monkeypatch)
    # the flat plan: transformer resident, encoders streamed (the flat 8 GiB guess leaves no room for them)
    assert flat.offload_policy == dm.OFFLOAD_GROUP
    assert flat.stream_text_encoders and not flat.stream_transformer
    fresh = _refine(flat)
    assert fresh.estimates["measured_runtime_headroom_mib"] == SEED_HEADROOM
    assert fresh.estimates["measured_dense_bf16"] is True
    assert fresh.resident_text_encoder_mib == 5941
    assert fresh.offload_policy == dm.OFFLOAD_GROUP and not fresh.stream_transformer
    # weights + seeded peak + overhead stay inside the planner's own safe budget
    assert 7393 + 5941 + 160 + SEED_HEADROOM + 2048 <= CARDS[card][0]


def test_a_16gb_card_keeps_the_streamed_transformer_plan(store, monkeypatch):
    flat = _flat_plan("16GB", monkeypatch)
    assert flat.offload_policy == dm.OFFLOAD_GROUP and flat.stream_transformer
    assert _refine(flat) is flat


def test_a_tight_budget_streams_what_does_not_fit(store, monkeypatch):
    # 2 GiB less than the L4: only what fits beside the transformer and the seeded peak stays
    CARDS["tight"] = (CARDS["L4"][0] - 2048, CARDS["L4"][1])
    try:
        flat = _flat_plan("tight", monkeypatch)
        assert not flat.stream_transformer
        fresh = _refine(flat)
        assert (
            fresh.resident_text_encoder_mib == CARDS["tight"][0] - 7393 - 160 - SEED_HEADROOM - 2048
        )
    finally:
        CARDS.pop("tight")


def test_the_bf16_kill_switch_restores_the_streamed_encoder(store, monkeypatch):
    flat = _flat_plan("L4", monkeypatch)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16", "0")
    assert _refine(flat) is flat


@pytest.mark.parametrize("speed", ["off", "max", "unknown"])
def test_unmeasured_tiers_stay_learned_only(store, monkeypatch, speed):
    flat = _flat_plan("L4", monkeypatch)
    assert _refine(flat, speed = speed) is flat


def test_other_targets_the_9b_and_other_families_stay_learned_only(store, monkeypatch):
    flat = _flat_plan("L4", monkeypatch)
    assert _refine(flat, pipe = _pipe(measured_target = False)) is flat
    assert _refine(flat, family = "flux.3-klein") is flat
    monkeypatch.setattr(
        dm, "_loaded_component_mib", lambda pipe: {**KLEIN_LOADED, "transformer": (17300, "dit")}
    )
    assert _refine(flat) is flat


def test_klein_tier_seed_value_and_request_scaling(store):
    m = dm.measured_image_runtime_mib
    kw = dict(dense_transformer_mib = 7393, dense_bf16 = True, dense_tier_seeds = True)
    assert m("flux.2-klein", "default", **kw) == SEED_HEADROOM
    # a request of four 1024^2 images: 4 x 2560 x 1.15 = 11776
    assert m("flux.2-klein", "default", batch_size = 4, **kw) == 11776
    assert m("flux.2-klein", "max", **kw) is None
    assert m("flux.2-klein", "default", dense_transformer_mib = 7393, dense_bf16 = True) is None
    assert dm.dense_bf16_seeded("flux.2-klein", "default", transformer_resident = True)
    assert not dm.dense_bf16_seeded("flux.2-klein", "default", transformer_resident = False)
