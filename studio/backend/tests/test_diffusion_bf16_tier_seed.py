# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A fresh bf16 Qwen-Image-2.1 load on the compiled default tier keeps its text encoder resident like a returning one.
Numbers from a Colab A100-SXM4-40GB load (the load's own estimates and recorded peaks). CPU only."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm  # noqa: E402

# unsloth/Qwen-Image-2.1 bf16 on an A100-40: loaded sizes from the measured-activation placement line
QWEN_A100_LOADED = {
    "transformer": (13572, "dit"),
    "text_encoder": (15535, "text_encoder"),
    "vae": (645, "other"),
}
A100_BUDGET = 37965
L4_BUDGET = 20321
ENVS = (
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION",
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_DENSE",
    "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT",
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16",
)
SEED_HEADROOM = 3840  # 3212 x 1.15 -> 3694, rounded up to 256 MiB
EAGER_HEADROOM = 5120  # 4432 x 1.15 -> 5097, rounded up to 256 MiB


@pytest.fixture
def store(tmp_path, monkeypatch):
    import core.inference.diffusion_measured_peaks as mp

    for name in ENVS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(mp.LEARNED_PEAKS_FILE_ENV, str(tmp_path / "peaks.json"))
    monkeypatch.delenv(mp.LEARNED_PEAKS_ENV, raising = False)
    mp._cache.update(path = None, mtime = None, data = None)
    monkeypatch.setattr(mp, "current_device_name", lambda: "NVIDIA A100-SXM4-40GB", raising = False)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(QWEN_A100_LOADED))
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: False)
    monkeypatch.setattr(dm, "denoiser_quant_label", lambda pipe: "dense:bfloat16")
    return mp


def _pipe(dtype = torch.bfloat16, measured_target = True):
    return types.SimpleNamespace(
        transformer = types.SimpleNamespace(dtype = dtype),
        _unsloth_dense_tier_seeds = measured_target,
    )


def _plan(
    budget = A100_BUDGET,
    total = 40536,
    stream_transformer = False,
):
    """The flat plan the A100-40 load logged: group offload, transformer resident, encoders streamed."""
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", budget + 2000, total)
    return dm.MemoryPlan(
        requested_mode = dm.MEMORY_MODE_AUTO,
        offload_policy = dm.OFFLOAD_GROUP,
        vae_tiling = False,
        vae_slicing = True,
        device_memory = memory,
        estimates = {
            "safe_device_budget_mib": budget,
            "base_overhead_mib": 2048,
            "text_encoder_dense_mib": 16689,
        },
        stream_text_encoders = True,
        stream_transformer = stream_transformer,
    )


def _refine(
    pipe,
    plan,
    speed = "default",
    family = "qwen-image-2.1",
):
    return dm.refine_plan_from_loaded_weights(pipe, plan, family = family, speed_mode = speed)


def test_a_fresh_a100_40_load_keeps_the_whole_text_encoder_resident(store):
    fresh = _refine(_pipe(), _plan())
    assert fresh.estimates["measured_runtime_headroom_mib"] == SEED_HEADROOM
    assert fresh.estimates["measured_dense_bf16"] is True
    assert fresh.estimates["measured_static_seed"] is True
    assert fresh.resident_text_encoder_mib == 15535
    assert fresh.offload_policy == dm.OFFLOAD_GROUP and not fresh.stream_transformer
    # weights + seeded peak + overhead stay inside the safe budget
    assert 13572 + 15535 + 645 + SEED_HEADROOM + 2048 <= A100_BUDGET


def test_the_fresh_plan_matches_a_returning_load(store, monkeypatch):
    fresh = _refine(_pipe(), _plan())
    store.record(
        family = "qwen-image-2.1",
        quant = "dense:bfloat16",
        speed_mode = "default",
        width = 1024,
        height = 1024,
        peak_mib = 3104,
    )
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16", "0")
    returning = _refine(_pipe(), _plan())
    assert returning.resident_text_encoder_mib == 15535
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16")
    both = _refine(_pipe(), _plan())
    assert both.resident_text_encoder_mib == fresh.resident_text_encoder_mib == 15535


def test_a_fresh_eager_load_keeps_the_text_encoder_resident(store):
    """Speed unset (the deferred profile) loads on the eager tier: its untiled-decode peak sizes the encoders."""
    fresh = _refine(_pipe(), _plan(), speed = "off")
    assert fresh.estimates["measured_runtime_headroom_mib"] == EAGER_HEADROOM
    assert fresh.resident_text_encoder_mib == 15535
    assert 13572 + 15535 + 645 + EAGER_HEADROOM + 2048 <= A100_BUDGET


def test_the_bf16_kill_switch_restores_the_streamed_encoder(store, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16", "0")
    plan = _plan()
    assert _refine(_pipe(), plan) is plan


def test_a_streamed_transformer_plan_is_untouched(store):
    """A flat plan that streams the transformer: the tier seed was measured beside a resident one only."""
    plan = _plan(budget = L4_BUDGET, total = 22563, stream_transformer = True)
    assert _refine(_pipe(), plan) is plan


def test_a_tight_budget_streams_what_does_not_fit(store):
    # 4 GiB less room: the encoders keep only what fits beside the transformer and the seeded peak
    fresh = _refine(_pipe(), _plan(budget = A100_BUDGET - 4096))
    assert (
        fresh.resident_text_encoder_mib == A100_BUDGET - 4096 - 13572 - 645 - SEED_HEADROOM - 2048
    )


@pytest.mark.parametrize("speed", ["max", "unknown"])
def test_unmeasured_tiers_stay_learned_only(store, speed):
    plan = _plan()
    assert _refine(_pipe(), plan, speed = speed) is plan


def test_other_targets_sizes_and_families_stay_learned_only(store, monkeypatch):
    plan = _plan()
    assert _refine(_pipe(measured_target = False), plan) is plan
    assert _refine(_pipe(), plan, family = "flux.3-klein") is plan
    monkeypatch.setattr(
        dm,
        "_loaded_component_mib",
        lambda pipe: {**QWEN_A100_LOADED, "transformer": (20000, "dit")},
    )
    assert _refine(_pipe(), plan) is plan


def test_tier_seed_values_and_request_scaling(store):
    m = dm.measured_image_runtime_mib
    kw = dict(dense_transformer_mib = 13572, dense_bf16 = True, dense_tier_seeds = True)
    assert m("qwen-image-2.1", "default", **kw) == SEED_HEADROOM
    # 4 MP: 4 x 3212 x 1.15 = 14775 -> 14848
    assert m("qwen-image-2.1", "default", width = 2048, height = 2048, **kw) == 14848
    assert m("qwen-image-2.1", "off", **kw) == EAGER_HEADROOM
    assert m("qwen-image-2.1", "max", **kw) is None
    assert m("qwen-image-2.1", "default", dense_transformer_mib = 13572, dense_bf16 = True) is None
    # the eager bf16 table is unchanged
    assert (
        m("flux.1", "off", dense_transformer_mib = 22681, dense_bf16 = True, dense_tier_seeds = True)
        == 4352
    )
    assert (
        m("flux.1", "default", dense_transformer_mib = 22681, dense_bf16 = True, dense_tier_seeds = True)
        is None
    )


def test_the_request_guard_reads_the_tier_seed_from_the_reserve(store):
    pipe = types.SimpleNamespace(
        _unsloth_dense_tier_seeds = True,
        _unsloth_peak_identity = ("qwen-image-2.1", "dense:bfloat16", "default"),
        _unsloth_measured_reserve = (
            SEED_HEADROOM,
            "qwen-image-2.1",
            "default",
            13572,
            None,
            None,
            None,
            False,
            True,
            False,
            True,
        ),
    )
    assert dm.measured_request_extra_mib(pipe, width = 1024, height = 1024) == 0
    assert dm.measured_request_extra_mib(pipe, width = 2048, height = 2048) == 14848 - SEED_HEADROOM


def _deferred_pipe():
    """Speed unset: placed on the eager tier from its seed, then the deferred profile engaged the default tier."""
    pipe = types.SimpleNamespace(
        _unsloth_dense_tier_seeds = True,
        _unsloth_peak_identity = ("qwen-image-2.1", "dense:bfloat16", "default"),
        _unsloth_measured_reserve = (
            EAGER_HEADROOM,
            "qwen-image-2.1",
            "off",
            13572,
            None,
            None,
            None,
            False,
            True,
            False,
            True,
        ),
    )
    setattr(pipe, dm.TIER_MOVED_ATTR, True)
    return pipe


def test_the_compiled_tier_after_a_deferred_switch_reads_its_seed_not_the_flat_estimate(store):
    """Before: the flat 8192 MiB estimate streamed 3 GiB of the encoder out and back on every compiled render."""
    pipe = _deferred_pipe()
    assert dm.measured_request_extra_mib(pipe, width = 1024, height = 1024) == 0
    assert (
        dm.measured_request_extra_mib(pipe, width = 1024, height = 1024, batch_size = 1, cfg = False) == 0
    )
    # 4 MP: the eager seed scales to 4 x 4432 x 1.15 = 20387 -> 20480, above the compiled tier's 14848
    assert dm.measured_request_extra_mib(pipe, width = 2048, height = 2048) == 20480 - EAGER_HEADROOM


def test_a_deferred_switch_without_a_tier_seed_keeps_the_flat_estimate(store, monkeypatch):
    monkeypatch.setitem(
        dm._MEASURED_DENSE_BF16_TIER_PEAK_MIB, "qwen-image-2.1", ({"off": 4432}, 13600)
    )
    pipe = _deferred_pipe()
    flat = dm.estimate_image_runtime_mib(
        width = 1024, height = 1024, batch_size = 1, family = "qwen-image-2.1"
    )
    assert (
        dm.measured_request_extra_mib(pipe, width = 1024, height = 1024)
        == int(flat) - EAGER_HEADROOM
        > 0
    )
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16", "0")
    assert (
        dm.measured_request_extra_mib(_deferred_pipe(), width = 1024, height = 1024)
        == int(flat) - EAGER_HEADROOM
    )
