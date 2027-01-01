# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import re

import pytest

import core.inference.diffusion_memory as dm
from core.inference.diffusion_memory import (
    MEMORY_MODE_BALANCED,
    MEMORY_MODE_FAST,
    MEMORY_MODE_LOW_VRAM,
    OFFLOAD_GROUP,
    OFFLOAD_MODEL,
    OFFLOAD_NONE,
    CalibratedImageActivation,
    DeviceMemory,
    calibrated_image_activation,
    plan_diffusion_memory,
)

# Planner inputs (MiB) logged by real loads.
QWEN21_GGUF = dict(model_dense_mib = 17_897, companion_dense_mib = 10_247, text_encoder_dense_mib = 8_959)
ZIMAGE_BF16 = dict(model_dense_mib = 31_326, companion_dense_mib = 7_820, text_encoder_dense_mib = 7_629)
FLUX1_BF16 = dict(model_dense_mib = 32_184, companion_dense_mib = 9_478, text_encoder_dense_mib = 9_318)
QWEN21_GGUF_BF16_TE = dict(
    model_dense_mib = 25_627, companion_dense_mib = 17_977, text_encoder_dense_mib = 16_689
)
LARGE_TE = dict(model_dense_mib = 19_288, companion_dense_mib = 12_288, text_encoder_dense_mib = 11_000)
SDXL = dict(model_dense_mib = 13_235, companion_dense_mib = 13_232, text_encoder_dense_mib = 3_119)
QWEN21_ACT = CalibratedImageActivation(
    text_encoder_mib = 1_498,
    denoise_mib = 794,
    decode_mib = 9_172,
    tiled_decode_mib = 590,
    max_canvas_mib = 2_960,
)
SMALL_VAE_ACT = CalibratedImageActivation(
    text_encoder_mib = 1_200,
    denoise_mib = 900,
    decode_mib = 3_000,
    tiled_decode_mib = 3_000,
    max_canvas_mib = 3_600,
)
GIB = 1024


def _target():
    return types.SimpleNamespace(device = "cuda", backend = "cuda", supports_model_cpu_offload = True)


def _card(total_gib, kind = "discrete_vram"):
    total = int(total_gib * GIB)
    return DeviceMemory("cuda", "cuda", kind, total - 1_229, total)


def _plan(
    total_gib,
    sizes,
    act,
    mode = None,
    explicit = False,
    kind = "discrete_vram",
):
    return plan_diffusion_memory(
        target = _target(),
        device_memory = _card(total_gib, kind),
        runtime_headroom_mib = 8192,
        requested_mode = mode,
        explicit_offload = explicit,
        calibrated_activation = act,
        **sizes,
    )


def _rank(plan, sizes):
    budget = plan.estimates["safe_device_budget_mib"]
    transformer = sizes["model_dense_mib"] - sizes["companion_dense_mib"]
    if plan.offload_policy == OFFLOAD_NONE:
        return 0
    if plan.offload_policy == OFFLOAD_GROUP and not plan.stream_transformer:
        return 2 if plan.vae_tiling else 1
    if plan.offload_policy == OFFLOAD_MODEL:
        if max(transformer, sizes["text_encoder_dense_mib"]) > budget:
            return 6
        return 4 if plan.vae_tiling else 3
    return 5


def test_16gb_qwen_image_21_keeps_the_transformer_resident_instead_of_streaming_every_step():
    flat = _plan(16, QWEN21_GGUF, None)
    assert flat.offload_policy == OFFLOAD_GROUP and flat.stream_transformer
    plan = _plan(16, QWEN21_GGUF, QWEN21_ACT)
    assert plan.offload_policy == OFFLOAD_GROUP
    assert plan.stream_transformer is False and plan.stream_text_encoders is True
    assert plan.vae_tiling is True and plan.vae_slicing is True
    assert "tiled" in plan.reasons[-1]


def test_14gb_qwen_image_21_offloads_whole_modules_instead_of_streaming_every_step():
    flat = _plan(15, QWEN21_GGUF, None)
    assert flat.offload_policy == OFFLOAD_GROUP and flat.stream_transformer
    plan = _plan(15, QWEN21_GGUF, QWEN21_ACT)
    assert plan.offload_policy == OFFLOAD_MODEL and plan.vae_tiling is True


def test_12gb_keeps_tiling_when_the_measured_decode_does_not_fit():
    flat = _plan(12, QWEN21_GGUF, None)
    plan = _plan(12, QWEN21_GGUF, QWEN21_ACT)
    assert flat.offload_policy == plan.offload_policy == OFFLOAD_MODEL
    assert flat.vae_tiling is plan.vae_tiling is True
    assert plan == flat


def test_whole_module_offload_untiles_a_decode_that_fits():
    flat = _plan(12, QWEN21_GGUF, None)
    plan = _plan(12, QWEN21_GGUF, SMALL_VAE_ACT)
    assert flat.offload_policy == plan.offload_policy == OFFLOAD_MODEL
    assert flat.vae_tiling is True and plan.vae_tiling is False


def test_whole_module_offload_untiles_when_the_resident_transformer_does_not_fit():
    act = CalibratedImageActivation(1_000, 800, 3_000, 600, 2_000)
    sizes = dict(model_dense_mib = 23_897, companion_dense_mib = 10_247, text_encoder_dense_mib = 8_959)
    plan = _plan(19, sizes, act)
    assert plan.offload_policy == OFFLOAD_MODEL and plan.vae_tiling is False


@pytest.mark.parametrize(
    "sizes, act, strict",
    [
        (QWEN21_GGUF, QWEN21_ACT, True),
        (QWEN21_GGUF, SMALL_VAE_ACT, True),
        (ZIMAGE_BF16, SMALL_VAE_ACT, True),
        (FLUX1_BF16, SMALL_VAE_ACT, True),
        (SDXL, SMALL_VAE_ACT, True),
        (ZIMAGE_BF16, CalibratedImageActivation(1_000, 800, 30_000, 600, 1_000), True),
        (QWEN21_GGUF, CalibratedImageActivation(1_000, 800, 3_000, 600, 9_000), False),
    ],
)
def test_more_vram_is_never_slower_and_never_slower_than_the_flat_plan(sizes, act, strict):
    last = None
    for step in range(4 * 8, 96 * 8 + 1):
        gib = step / 8
        flat = _plan(gib, sizes, None)
        plan = _plan(gib, sizes, act)
        rank = _rank(plan, sizes)
        assert rank <= _rank(flat, sizes), (gib, plan.reasons)
        if last is not None:
            assert rank <= last[1] or (not strict and plan == flat), (gib, last, plan.reasons)
        last = (gib, rank)


@pytest.mark.parametrize("max_speed", [False, True])
@pytest.mark.parametrize("family", ["qwen-image-2.1", "flux.1", "flux.2-klein", "z-image"])
@pytest.mark.parametrize(
    "sizes", [QWEN21_GGUF, QWEN21_GGUF_BF16_TE, LARGE_TE, ZIMAGE_BF16, FLUX1_BF16]
)
def test_a_module_taken_off_streaming_fits_beside_its_own_phase(sizes, family, max_speed):
    act = calibrated_image_activation(family, max_speed = max_speed)
    transformer = sizes["model_dense_mib"] - sizes["companion_dense_mib"]
    te = sizes["text_encoder_dense_mib"]
    others = sizes["companion_dense_mib"] - te
    for step in range(4 * 8, 96 * 8 + 1):
        gib = step / 8
        flat = _plan(gib, sizes, None)
        plan = _plan(gib, sizes, act)
        if plan == flat or flat.offload_policy != OFFLOAD_GROUP or not flat.stream_transformer:
            continue
        free = _card(gib).free_mib - dm.DEFAULT_BASE_OVERHEAD_MIB
        assert transformer + act.max_canvas_mib <= free, (gib, plan.reasons)
        if plan.offload_policy == OFFLOAD_MODEL:
            assert te + act.text_encoder_mib <= free and others + act.tiled_decode_mib <= free, (
                gib,
                plan.reasons,
            )


def test_a_largest_canvas_denoise_that_would_not_fit_keeps_the_transformer_off_the_resident_tiers():
    act = CalibratedImageActivation(1_000, 800, 3_000, 600, 6_000)
    assert _plan(16, QWEN21_GGUF, act) == _plan(16, QWEN21_GGUF, None)
    assert _plan(17, QWEN21_GGUF, act).offload_policy == OFFLOAD_MODEL
    plan = _plan(18, QWEN21_GGUF, act)
    assert plan.offload_policy == OFFLOAD_GROUP and plan.stream_transformer is False


def test_an_unknown_free_reading_keeps_the_flat_plan():
    card = DeviceMemory("cuda", "cuda", "discrete_vram", None, 16 * GIB)
    kw = dict(target = _target(), device_memory = card, runtime_headroom_mib = 8192, **QWEN21_GGUF)
    assert plan_diffusion_memory(calibrated_activation = QWEN21_ACT, **kw) == plan_diffusion_memory(
        **kw
    )


@pytest.mark.parametrize(
    "mode, explicit",
    [
        (MEMORY_MODE_LOW_VRAM, False),
        (MEMORY_MODE_BALANCED, False),
        (None, True),
    ],
)
def test_explicit_modes_keep_the_flat_plan(mode, explicit):
    for gib in (6, 8, 12, 16, 20, 24, 48):
        assert _plan(gib, QWEN21_GGUF, QWEN21_ACT, mode, explicit) == _plan(
            gib, QWEN21_GGUF, None, mode, explicit
        )


def test_fast_that_offloads_takes_the_calibrated_auto_plan():
    for gib in (6, 8, 12, 16, 20, 24, 48):
        fast = _plan(gib, QWEN21_GGUF, QWEN21_ACT, MEMORY_MODE_FAST)
        auto = _plan(gib, QWEN21_GGUF, QWEN21_ACT)
        if fast.offload_policy == OFFLOAD_NONE and not fast.estimates.get("fast_fell_back_to_auto"):
            continue
        assert fast.estimates == {**auto.estimates, "fast_fell_back_to_auto": 1}
        assert (fast.offload_policy, fast.stream_transformer, fast.vae_tiling) == (
            auto.offload_policy,
            auto.stream_transformer,
            auto.vae_tiling,
        )


def test_unified_memory_keeps_the_flat_plan():
    for gib in (8, 16, 32):
        assert _plan(gib, QWEN21_GGUF, QWEN21_ACT, kind = "unified_memory") == _plan(
            gib, QWEN21_GGUF, None, kind = "unified_memory"
        )


def test_an_unknown_split_keeps_the_flat_plan():
    sizes = dict(QWEN21_GGUF, companion_dense_mib = None, text_encoder_dense_mib = None)
    for gib in (8, 16, 24):
        assert _plan(gib, sizes, QWEN21_ACT) == _plan(gib, sizes, None)


def test_only_measured_families_are_calibrated():
    assert calibrated_image_activation(None) is None
    assert calibrated_image_activation("hidream-i1") is None
    assert calibrated_image_activation("qwen-image-edit") is None
    assert calibrated_image_activation("qwen-image") is None
    assert calibrated_image_activation("sdxl").resident_only
    assert not calibrated_image_activation("flux.1").resident_only
    for family, tiers in dm._MEASURED_IMAGE_ACTIVATION_MIB.items():
        for max_speed, raw in zip((False, True), tiers):
            act = calibrated_image_activation(family, max_speed = max_speed)
            assert act.tiled_decode_mib <= act.decode_mib
            assert act.headroom(False) >= max(raw[:4]) and act.max_canvas_mib >= raw[4]
        assert all(m >= d for m, d in zip(tiers[1], tiers[0]))
    assert calibrated_image_activation("qwen-image-2.1") == calibrated_image_activation(
        "qwen-image-2.1", max_speed = True
    )


def test_a_text_encoder_that_cannot_run_whole_keeps_streaming():
    act = calibrated_image_activation("qwen-image-2.1", max_speed = False)
    assert _plan(15, LARGE_TE, act) == _plan(15, LARGE_TE, None)


def test_16gb_qwen_image_21_at_the_max_speed_tier_keeps_streaming_the_transformer():
    act = calibrated_image_activation("qwen-image-2.1", max_speed = True)
    assert _plan(16, QWEN21_GGUF, act) == _plan(16, QWEN21_GGUF, None)
    plan = _plan(22, QWEN21_GGUF, act)
    assert plan.offload_policy == OFFLOAD_GROUP and plan.stream_transformer is False


# Real max-tier load of qwen-image-2.1-Q8_0.gguf, transformer_quant=none (plain GGUF, no offload groups).
QWEN21_Q8_GGUF = dict(
    model_dense_mib = 17_210, companion_dense_mib = 9_560, text_encoder_dense_mib = 8_916
)
# Real max-tier load of unsloth/Qwen-Image-2.1-GGUF (auto: INT8 DiT + INT8 TE).
QWEN21_AUTO_INT8 = dict(
    model_dense_mib = 18_128, companion_dense_mib = 10_680, text_encoder_dense_mib = 9_345
)


@pytest.mark.parametrize(
    "total_gib, used_mib, sizes",
    [
        (22, 1_229, QWEN21_GGUF),
        (24, 2_400, QWEN21_GGUF),
        (24, 2_700, QWEN21_GGUF),
        (24, 1_229, QWEN21_AUTO_INT8),
        (24, 3_000, QWEN21_AUTO_INT8),
        # tightest cells: a capped B200 rendered 2048x2048 here without OOM
        (22, 1_850, QWEN21_Q8_GGUF),
        (24, 3_850, QWEN21_Q8_GGUF),
    ],
)
def test_a_resident_transformer_is_not_demoted_for_the_2048_worst_case(total_gib, used_mib, sizes):
    # Demoting would upload the whole transformer on every 1024 render.
    act = calibrated_image_activation("qwen-image-2.1", max_speed = True)
    total = int(total_gib * GIB)
    card = DeviceMemory("cuda", "cuda", "discrete_vram", total - used_mib, total)
    kwargs = dict(target = _target(), device_memory = card, runtime_headroom_mib = 8192, **sizes)
    flat = plan_diffusion_memory(**kwargs)
    assert flat.offload_policy == OFFLOAD_GROUP and flat.stream_transformer is False
    plan = plan_diffusion_memory(calibrated_activation = act, **kwargs)
    assert plan.offload_policy == OFFLOAD_GROUP and plan.stream_transformer is False
    assert not any("2048 denoise" in reason for reason in plan.reasons)


def test_the_shipped_qwen_image_21_figures_never_stream_the_transformer_on_16gb():
    act = calibrated_image_activation("qwen-image-2.1", max_speed = False)
    plan = _plan(16, QWEN21_GGUF, act)
    assert plan.offload_policy == OFFLOAD_MODEL and plan.vae_tiling is False
    card = DeviceMemory("cuda", "cuda", "discrete_vram", 16 * GIB - 512, 16 * GIB)
    plan = plan_diffusion_memory(
        target = _target(),
        device_memory = card,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **QWEN21_GGUF,
    )
    assert plan.offload_policy == OFFLOAD_GROUP and plan.stream_transformer is False
    assert plan.vae_tiling is True
    for gib in (18, 20):
        plan = _plan(gib, QWEN21_GGUF, act)
        assert plan.offload_policy == OFFLOAD_GROUP and plan.stream_transformer is False


def test_the_requested_speed_tier_picks_the_figures(monkeypatch):
    import inspect

    import core.inference.diffusion as d

    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target: True)
    fam = types.SimpleNamespace(name = "qwen-image-2.1")
    nvidia = types.SimpleNamespace(backend = "cuda", vendor = "nvidia")
    default = calibrated_image_activation("qwen-image-2.1", max_speed = False)
    maxed = calibrated_image_activation("qwen-image-2.1", max_speed = True)
    assert default != maxed
    assert d._calibrated_activation(fam, nvidia) == maxed
    seen = []

    @d._plans_at_requested_speed
    def load(**kwargs):
        seen.append(d._calibrated_activation(fam, nvidia))

    cases = [(None, default), ("off", default), ("eager", default), ("default", default)]
    cases += [("max", maxed), (" MAX ", maxed), ("bogus", maxed)]
    for mode, want in cases:
        load(speed_mode = mode)
        assert seen.pop() == want, mode
    load()
    assert seen.pop() == default
    assert d._calibrated_activation(fam, nvidia) == maxed
    for fn in (
        d.DiffusionBackend.load_pipeline,
        d.DiffusionBackend._pipeline_planned_denoiser_scheme,
    ):
        assert "speed_mode" in inspect.signature(fn).parameters
        assert fn.__wrapped__ is not None


def test_only_nvidia_with_a_confirmed_subquadratic_kernel_is_calibrated(monkeypatch):
    import core.inference.diffusion as d

    fam = types.SimpleNamespace(name = "qwen-image-2.1")
    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target: True)
    for backend, vendor in (
        ("cuda", "amd"),
        ("cuda", None),
        ("xpu", "intel"),
        ("mps", "apple"),
        ("cpu", None),
    ):
        assert (
            d._calibrated_activation(fam, types.SimpleNamespace(backend = backend, vendor = vendor))
            is None
        )
    nvidia = types.SimpleNamespace(backend = "cuda", vendor = "nvidia")
    assert d._calibrated_activation(types.SimpleNamespace(name = "hidream-i1"), nvidia) is None
    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target: False)
    assert d._calibrated_activation(fam, nvidia) is None

    def boom(target):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", boom)
    assert d._calibrated_activation(fam, nvidia) is None


def test_an_fp32_promoted_family_keeps_the_flat_plan(monkeypatch):
    import torch

    import core.inference.diffusion as d
    from core.inference.diffusion_families import detect_family

    import core.inference.diffusion_fp16_guard as guard

    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target: True)
    zimage = detect_family("unsloth/Z-Image-Turbo-GGUF")
    assert zimage.name == "z-image" and zimage.fp16_incompatible
    flux = types.SimpleNamespace(name = "flux.1")

    def on(dtype):
        return types.SimpleNamespace(backend = "cuda", vendor = "nvidia", dtype = dtype)

    monkeypatch.setattr(guard, "fp16_promotes_to_fp32", lambda fam: True)
    assert d._calibrated_activation(zimage, on(torch.float16)) is None
    monkeypatch.setattr(guard, "fp16_promotes_to_fp32", lambda fam: False)
    assert d._calibrated_activation(zimage, on(torch.float16)) is not None
    assert d._calibrated_activation(zimage, on(torch.float32)) is None
    assert d._calibrated_activation(zimage, on(torch.bfloat16)) is not None
    assert d._calibrated_activation(flux, on(torch.float16)) is not None


def test_a_reference_family_the_guard_cannot_size_keeps_the_flat_plan(monkeypatch):
    import core.inference.diffusion as d
    from core.inference.diffusion_families import detect_family

    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target: True)
    nvidia = types.SimpleNamespace(backend = "cuda", vendor = "nvidia")
    klein = detect_family("black-forest-labs/FLUX.2-klein-4B")
    assert klein.name == "flux.2-klein" and klein.reference and not klein.reference_resolutions
    assert d._calibrated_activation(klein, nvidia) is None
    qwen = detect_family("Qwen/Qwen-Image-2.1")
    assert qwen.name == "qwen-image-2.1" and qwen.reference_resolutions
    assert d._calibrated_activation(qwen, nvidia) is not None


def test_an_explicit_auto_mode_ignores_the_legacy_offload_flag():
    for gib in (12, 16, 20):
        assert _plan(gib, QWEN21_GGUF, QWEN21_ACT, "auto", True) == _plan(
            gib, QWEN21_GGUF, QWEN21_ACT, "auto"
        )
    assert _plan(16, QWEN21_GGUF, QWEN21_ACT, "auto", True) != _plan(
        16, QWEN21_GGUF, None, "auto", True
    )


def _resident_after_placement(plan, sizes):
    if plan.offload_policy == OFFLOAD_NONE:
        return sizes["model_dense_mib"]
    if plan.offload_policy == OFFLOAD_GROUP and not plan.stream_transformer:
        return sizes["model_dense_mib"] - sizes["text_encoder_dense_mib"]
    return 0


@pytest.mark.parametrize("max_speed", [False, True])
@pytest.mark.parametrize("tile_side", [256, dm.DEFAULT_VAE_TILE_SIDE])
@pytest.mark.parametrize("sizes", [QWEN21_GGUF, QWEN21_GGUF_BF16_TE])
def test_generation_guard_never_refuses_the_calibrated_2048_canvas_on_a_promoted_tier(
    max_speed, tile_side, sizes
):
    act = calibrated_image_activation("qwen-image-2.1", max_speed = max_speed)
    promoted = 0
    for step in range(10 * 4, 48 * 4 + 1):
        gib = step / 4
        plan = _plan(gib, sizes, act)
        resident = plan.offload_policy == OFFLOAD_GROUP and not plan.stream_transformer
        if "calibrated_headroom_mib" not in plan.estimates and not resident:
            continue
        promoted += 1
        total = int(gib * GIB)
        free = max(0, total - 1_229 - _resident_after_placement(plan, sizes))
        verdict = dm.raise_on_image_activation_shortfall(
            device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", free, total),
            width = 2048,
            height = 2048,
            family = "qwen-image-2.1",
            vae_tile_side = tile_side,
            vae_sliced = True,
        )
        assert verdict.action in (dm.ACTIVATION_RUN, dm.ACTIVATION_TILE), (gib, plan.reasons)
    assert promoted > 0


def _guard(
    free,
    total,
    *,
    calibrated,
    tile_side = 256,
    **kw,
):
    return dm.image_activation_verdict(
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", free, total),
        family = kw.pop("family", "qwen-image-2.1"),
        vae_tile_side = tile_side,
        vae_sliced = True,
        calibrated_placement = calibrated,
        **kw,
    )


def _fits(verdict):
    overhead = dm.DEFAULT_BASE_OVERHEAD_MIB
    if verdict.needed_mib + overhead <= verdict.budget_mib:
        return True
    return verdict.tiled_needed_mib is not None and (
        verdict.tiled_needed_mib + overhead <= verdict.budget_mib
    )


# Untiled references exceed the test's free budget but stay under the flat plan.
SIX_REFS = dict(width = 512, height = 512, condition_pixels = int(6 * 512 * 512 * 0.32))


def test_references_on_a_calibrated_tier_are_checked_against_the_free_budget():
    total = 16 * GIB
    free = 4_266 + 1_229
    flat = _guard(free, total, calibrated = False, **SIX_REFS)
    assert flat.action != dm.ACTIVATION_REFUSE
    assert "fewer input images" not in _guard(free, total, calibrated = True, **SIX_REFS).message
    free, pixels = 6_600, SIX_REFS["condition_pixels"]
    prices = lambda w, h, pictures, detail: {"condition_pixels": pixels * pictures // 6}  # noqa: E731
    advice = dm.RequestAdvice(pictures = 6, prices = prices)
    verdict = _guard(free, total, calibrated = True, advice = advice, **SIX_REFS)
    assert verdict.action == dm.ACTIVATION_REFUSE
    assert "balanced memory mode" in verdict.message
    fewer = int(re.search(r"fewer input images \((\d) fits?\)", verdict.message).group(1))
    for pictures in range(1, 7):
        asked = {**SIX_REFS, "condition_pixels": pixels * pictures // 6}
        made = _guard(free, total, calibrated = True, **asked).action != dm.ACTIVATION_REFUSE
        assert made == (pictures <= fewer), pictures


def test_references_on_a_calibrated_tier_run_when_they_fit():
    verdict = _guard(20 * GIB, 24 * GIB, calibrated = True, **SIX_REFS)
    assert verdict.action == dm.ACTIVATION_RUN


@pytest.mark.parametrize("sizes", [QWEN21_GGUF, QWEN21_GGUF_BF16_TE])
def test_conditioned_requests_on_every_promoted_tier_never_skip_the_budget(sizes):
    act = calibrated_image_activation("qwen-image-2.1", max_speed = True)
    for step in range(10 * 4, 48 * 4 + 1):
        gib = step / 4
        plan = _plan(gib, sizes, act)
        if "calibrated_headroom_mib" not in plan.estimates:
            continue
        total = int(gib * GIB)
        free = max(0, total - 1_229 - _resident_after_placement(plan, sizes))
        for kw in (SIX_REFS, dict(width = 1024, height = 1024, controlnet = True)):
            verdict = _guard(free, total, calibrated = True, **kw)
            assert verdict.action == dm.ACTIVATION_REFUSE or _fits(verdict), (gib, kw)


@pytest.mark.parametrize("family", ["flux.1", "qwen-image-2.1"])
def test_controlnet_on_a_calibrated_tier_budgets_its_forward_and_residuals(family):
    total = 24 * GIB
    free = 6 * GIB
    kw = dict(width = 1024, height = 1024, family = family)
    plain = _guard(free, total, calibrated = True, **kw)
    assert plain.action != dm.ACTIVATION_REFUSE
    verdict = _guard(free, total, calibrated = True, controlnet = True, **kw)
    assert verdict.action == dm.ACTIVATION_REFUSE
    assert verdict.needed_mib > plain.needed_mib
    assert "with ControlNet" in verdict.message
    assert "without ControlNet" in verdict.message
    assert "balanced memory mode" in verdict.message
    assert "fewer input images" not in verdict.message
    roomy = _guard(40 * GIB, 48 * GIB, calibrated = True, controlnet = True, **kw)
    assert roomy.action == dm.ACTIVATION_RUN


@pytest.mark.parametrize("free", [1_500, 3_000, 5_000, 8_000, 12_000, 30_000])
@pytest.mark.parametrize("tile_side", [None, 256, dm.DEFAULT_VAE_TILE_SIDE])
@pytest.mark.parametrize(
    "kw",
    [
        dict(width = 512, height = 512),
        dict(width = 1024, height = 1024),
        dict(width = 2048, height = 2048),
        dict(width = 1024, height = 1024, batch_size = 2),
        dict(width = 1344, height = 768, family = "flux.1"),
    ],
)
def test_unconditioned_requests_on_a_calibrated_tier_are_unchanged(free, tile_side, kw):
    flat = _guard(free, 16 * GIB, calibrated = False, tile_side = tile_side, **dict(kw))
    cal = _guard(free, 16 * GIB, calibrated = True, tile_side = tile_side, **dict(kw))
    assert cal == flat


@pytest.mark.parametrize("free", [1_500, 3_000, 5_000, 8_000, 12_000, 30_000])
@pytest.mark.parametrize(
    "kw",
    [
        SIX_REFS,
        dict(width = 1024, height = 1024, condition_pixels = 1024 * 1024),
        dict(width = 1024, height = 1024),
    ],
)
def test_flat_tiers_ignore_the_controlnet_flag(free, kw):
    base = _guard(free, 16 * GIB, calibrated = False, **dict(kw))
    with_cn = _guard(free, 16 * GIB, calibrated = False, controlnet = True, **dict(kw))
    assert with_cn.action == base.action
    assert (with_cn.needed_mib, with_cn.tiled_needed_mib) == (
        base.needed_mib,
        base.tiled_needed_mib,
    )


def test_generate_passes_the_calibrated_placement_and_controlnet_to_the_guard():
    import ast
    import inspect

    import core.inference.diffusion as d

    # Compare parsed keyword values, not source text, so a reflow of the call cannot fail this.
    want = {
        "calibrated_placement": ast.dump(
            ast.parse('bool(getattr(state, "calibrated_placement", False))', mode = "eval").body
        ),
        "controlnet": ast.dump(
            ast.parse('workflow == "controlnet" and control_pil is not None', mode = "eval").body
        ),
    }
    calls = [
        {kw.arg: ast.dump(kw.value) for kw in node.keywords if kw.arg in want}
        for node in ast.walk(ast.parse(inspect.getsource(d)))
        if isinstance(node, ast.Call)
    ]
    assert (
        want in calls
    ), "no guard call passes both the calibrated placement and the ControlNet flag"


# Real Tesla T4 load of stabilityai/stable-diffusion-xl-base-1.0 at fp16: the planner inputs it logged.
SDXL_FP16 = dict(model_dense_mib = 6_775, companion_dense_mib = 6_775, text_encoder_dense_mib = 1_559)


def _t4_plan(act, mode = None):
    return plan_diffusion_memory(
        target = _target(),
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", 14_807, 14_912),
        runtime_headroom_mib = 8192,
        requested_mode = mode,
        calibrated_activation = act,
        **SDXL_FP16,
    )


def test_sdxl_measured_activation_keeps_a_t4_resident():
    act = calibrated_image_activation("sdxl")
    assert _t4_plan(None).offload_policy == OFFLOAD_MODEL
    assert _t4_plan(None, MEMORY_MODE_FAST).offload_policy == OFFLOAD_MODEL
    for mode in (None, MEMORY_MODE_FAST):
        plan = _t4_plan(act, mode)
        assert plan.offload_policy == OFFLOAD_NONE, mode
        assert not plan.vae_tiling and not plan.vae_slicing
    # low_vram streams the denoiser and the encoders (the applier gives a U-Net the whole-module tier).
    low = _t4_plan(act, MEMORY_MODE_LOW_VRAM)
    assert low.offload_policy == OFFLOAD_GROUP and low.stream_text_encoders and low.vae_tiling
    assert _t4_plan(act, MEMORY_MODE_BALANCED).offload_policy == OFFLOAD_GROUP


def test_sdxl_measured_activation_only_ever_adds_the_resident_tier():
    act = calibrated_image_activation("sdxl")
    resident_from = None
    for gib in (6, 8, 10, 12, 14, 15, 16, 20, 24, 48):
        flat, plan = _plan(gib, SDXL_FP16, None), _plan(gib, SDXL_FP16, act)
        if plan.offload_policy != flat.offload_policy:
            assert plan.offload_policy == OFFLOAD_NONE, gib
        if plan.offload_policy == OFFLOAD_NONE and resident_from is None:
            resident_from = gib
        if resident_from is not None:
            assert plan.offload_policy == OFFLOAD_NONE, gib
    assert resident_from == 15
    assert _plan(12, SDXL_FP16, act).offload_policy == OFFLOAD_MODEL


@pytest.mark.parametrize("width, height", [(1024, 1024), (1152, 896), (768, 768)])
def test_sdxl_controlnet_still_runs_after_the_t4_resident_promotion(monkeypatch, width, height):
    monkeypatch.setattr(dm, "_vram_budget_fraction", lambda: 0.97)
    hint = "sdxl stabilityai/stable-diffusion-xl-base-1.0"
    flat, plan = _t4_plan(None), _t4_plan(calibrated_image_activation("sdxl"))
    assert flat.offload_policy == OFFLOAD_MODEL and plan.offload_policy == OFFLOAD_NONE
    resident_free = 14_807 - SDXL_FP16["model_dense_mib"]
    kw = dict(width = width, height = height, family = hint, tile_side = dm.DEFAULT_VAE_TILE_SIDE)
    before = _guard(14_807, 14_912, calibrated = False, controlnet = True, **kw)
    after = _guard(
        resident_free,
        14_912,
        calibrated = "calibrated_headroom_mib" in plan.estimates,
        controlnet = True,
        **kw,
    )
    assert before.action != dm.ACTIVATION_REFUSE
    assert after.action != dm.ACTIVATION_REFUSE, after
    plain = _guard(resident_free, 14_912, calibrated = True, **kw)
    assert after == plain


def test_controlnet_surcharge_still_applies_to_transformer_families_named_like_sdxl():
    assert dm._resident_only_hint("sdxl stabilityai/stable-diffusion-xl-base-1.0")
    assert not dm._resident_only_hint("flux.1 someone/flux-sdxl-style")
    assert not dm._resident_only_hint("")
    assert not dm._resident_only_hint(None)
    kw = dict(width = 1024, height = 1024, family = "flux.1 someone/flux-sdxl-style")
    assert (
        _guard(6 * GIB, 24 * GIB, calibrated = True, controlnet = True, **kw).action
        == dm.ACTIVATION_REFUSE
    )


# Planner inputs as logged by a real Colab L4 load of Alpha-VLLM/Lumina-Image-2.0 at bf16.
LUMINA2_BF16 = dict(model_dense_mib = 10_124, companion_dense_mib = 5_149, text_encoder_dense_mib = 4_959)
LUMINA2_INT8 = dict(LUMINA2_BF16, model_dense_mib = 7_876)


def _l4_plan(sizes, act):
    return plan_diffusion_memory(
        target = _target(),
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", 22_369, 22_563),
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **sizes,
    )


def test_lumina_2_measured_activation_keeps_the_int8_transformer_resident_on_16gb():
    act = calibrated_image_activation("lumina-2")
    flat, plan = _plan(16, LUMINA2_INT8, None), _plan(16, LUMINA2_INT8, act)
    assert flat.offload_policy == OFFLOAD_GROUP and flat.stream_transformer
    assert plan.offload_policy == OFFLOAD_GROUP
    assert plan.stream_transformer is False and plan.stream_text_encoders is True
    assert not plan.vae_tiling


def test_lumina_2_measured_activation_keeps_int8_resident_on_an_l4():
    """bf16 keeps streaming the encoder: its measured first-decode peak leaves it short of resident."""
    act = calibrated_image_activation("lumina-2", max_speed = False)
    for sizes in (LUMINA2_BF16, LUMINA2_INT8):
        flat = _l4_plan(sizes, None)
        assert flat.offload_policy == OFFLOAD_GROUP and flat.stream_text_encoders
    plan = _l4_plan(LUMINA2_INT8, act)
    assert plan.offload_policy == OFFLOAD_NONE and not plan.vae_tiling
    assert _l4_plan(LUMINA2_BF16, act).offload_policy == OFFLOAD_GROUP


def test_lumina_2_measured_activation_never_picks_a_slower_tier():
    for sizes in (LUMINA2_BF16, LUMINA2_INT8):
        act = calibrated_image_activation("lumina-2")
        best = None
        for gib in (8, 10, 12, 14, 15, 16, 18, 20, 22, 24, 32, 48):
            flat, plan = _plan(gib, sizes, None), _plan(gib, sizes, act)
            rank = _rank(plan, sizes)
            assert rank <= _rank(flat, sizes), (gib, plan.reasons)
            assert best is None or rank <= best, gib
            best = rank


def _whole_module(
    monkeypatch,
    plan,
    *,
    family = "lumina-2",
    dense_bf16 = True,
    h2d = 11.0,
    tflops = 76.0,
):
    """Runs prefer_whole_module_offload with probe defaults that an L4 load logged."""
    monkeypatch.delenv(dm.WHOLE_MODULE_OFFLOAD_ENV, raising = False)
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: (h2d, tflops))
    monkeypatch.setattr(dm, "_denoiser_is_dense_bf16", lambda pipe: dense_bf16)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: {})
    pipe = types.SimpleNamespace(transformer = object())
    return pipe, dm.prefer_whole_module_offload(pipe, plan, steps = 50, family = family)


def test_lumina_2_bf16_keeps_the_whole_module_offload_the_flat_plan_took(monkeypatch):
    """A resident-transformer plan measured slower per render on an L4, so whole-module offload stays."""
    act = calibrated_image_activation("lumina-2", max_speed = False)
    flat, plan = _plan(16, LUMINA2_BF16, None), _plan(16, LUMINA2_BF16, act)
    assert flat.stream_transformer and not plan.stream_transformer
    _, flat_whole = _whole_module(monkeypatch, flat)
    _, kept = _whole_module(monkeypatch, plan)
    assert flat_whole.offload_policy == kept.offload_policy == OFFLOAD_MODEL
    for field in ("stream_transformer", "stream_text_encoders", "vae_tiling", "vae_slicing"):
        assert getattr(kept, field) == getattr(flat_whole, field), field
    assert "calibrated_headroom_mib" not in kept.estimates
    for kw in (dict(dense_bf16 = False), dict(family = "z-image"), dict(h2d = 200.0)):
        pipe, other = _whole_module(monkeypatch, plan, **kw)
        assert other is plan, kw
        assert getattr(pipe, dm.WHOLE_TIER_ATTR, None) is None


# Split SDXL bf16 / fp16 single-file or repo sizes (PR #19497): 5056 U-Net + 160 VAE + 1559 CLIP encoders.
SDXL_SPLIT = dict(model_dense_mib = 6_775, companion_dense_mib = 1_719, text_encoder_dense_mib = 1_559)


def _nvidia_target():
    return types.SimpleNamespace(
        device = "cuda", backend = "cuda", vendor = "nvidia", supports_model_cpu_offload = True
    )


@pytest.mark.parametrize(
    "total_gib, free_mib, want_policy, want_stream_te, want_stream_tr, want_tile",
    [
        (6, 4_915, OFFLOAD_MODEL, False, True, True),
        (8, 7_300, OFFLOAD_GROUP, True, False, True),
        (10, 9_011, OFFLOAD_GROUP, True, False, True),
        (12, 11_059, OFFLOAD_GROUP, True, False, False),
        (15, 14_807, OFFLOAD_NONE, False, True, False),
        (16, 15_155, OFFLOAD_NONE, False, True, False),
        (24, 23_347, OFFLOAD_NONE, False, True, False),
    ],
)
def test_sdxl_resident_tier_across_nvidia_card_sizes(
    monkeypatch, total_gib, free_mib, want_policy, want_stream_te, want_stream_tr, want_tile
):
    monkeypatch.delenv(dm.SDXL_RESIDENT_TIER_ENV, raising = False)
    monkeypatch.setattr(dm.sys, "platform", "linux")
    act = calibrated_image_activation("sdxl")
    mem = DeviceMemory("cuda", "cuda", "discrete_vram", free_mib, int(total_gib * GIB))
    plan = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **SDXL_SPLIT,
    )
    assert plan.offload_policy == want_policy
    assert plan.stream_text_encoders is want_stream_te
    assert plan.stream_transformer is want_stream_tr
    assert plan.vae_tiling is want_tile
    if want_policy == OFFLOAD_GROUP and not want_stream_tr:
        assert plan.estimates["calibrated_slack_mib"] == dm.calibrated_slack_mib(mem)
        if want_tile:
            assert plan.estimates[dm.MEASURED_VAE_TILE_SIDE_KEY] == 512
        else:
            assert dm.MEASURED_VAE_TILE_SIDE_KEY not in plan.estimates


def test_sdxl_resident_tier_windows_wddm_slack_protects_bf16_and_promotes_smaller_unet(monkeypatch):
    """Windows WDDM uses 1,700 MiB slack (above the 7,428 MiB measured compiled+CUDA-graph bf16
    reservation): real 6,616 MiB bf16 promotes only at >= 7,496 MiB free, while an int8-sized
    U-Net promotes on 8 GiB Windows (7,106 MiB free) with >1.3 GiB planner headroom."""
    monkeypatch.delenv(dm.SDXL_RESIDENT_TIER_ENV, raising = False)
    monkeypatch.setattr(dm.sys, "platform", "win32")
    act = calibrated_image_activation("sdxl")
    mem_8g = DeviceMemory("cuda", "cuda", "discrete_vram", 7_106, 8 * GIB)
    assert dm.calibrated_slack_mib(mem_8g) == 1_700

    # Real 6,616 MiB single-file checkpoint boundary: 6,616 - 1,560 + 740 + 1,700 = 7,496 MiB.
    real_ckpt = dict(model_dense_mib = 6_616, companion_dense_mib = 1_719, text_encoder_dense_mib = 1_560)
    below = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", 7_495, 8 * GIB),
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **real_ckpt,
    )
    assert below.offload_policy == OFFLOAD_MODEL
    at_boundary = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", 7_496, 8 * GIB),
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **real_ckpt,
    )
    assert at_boundary.offload_policy == OFFLOAD_GROUP
    assert at_boundary.stream_text_encoders is True and at_boundary.stream_transformer is False
    assert at_boundary.vae_tiling is True

    # Real int8-sized SDXL U-Net (3,144 MiB) + companions (1,719 MiB) fits cleanly on 8 GiB Windows.
    int8_plan = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem_8g,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        model_dense_mib = 3_144 + 1_719,
        companion_dense_mib = 1_719,
        text_encoder_dense_mib = 1_559,
    )
    assert int8_plan.offload_policy == OFFLOAD_GROUP
    assert int8_plan.stream_text_encoders is True and int8_plan.stream_transformer is False
    assert int8_plan.vae_tiling is True
    assert int8_plan.estimates["calibrated_slack_mib"] == 1_700
    assert int8_plan.estimates[dm.MEASURED_VAE_TILE_SIDE_KEY] == 512


def test_sdxl_resident_tier_kill_switch_and_non_nvidia_gates(monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "linux")
    act = calibrated_image_activation("sdxl")
    mem_8g = DeviceMemory("cuda", "cuda", "discrete_vram", 7_300, 8 * GIB)
    mem_t4 = DeviceMemory("cuda", "cuda", "discrete_vram", 14_807, 14_912)

    # Kill switch disables ONLY the new U-Net resident tier, leaving T4 all-resident untouched.
    monkeypatch.setenv(dm.SDXL_RESIDENT_TIER_ENV, "0")
    off_8g = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem_8g,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **SDXL_SPLIT,
    )
    assert off_8g.offload_policy == OFFLOAD_MODEL
    assert dm.MEASURED_VAE_TILE_SIDE_KEY not in off_8g.estimates
    still_t4 = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem_t4,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **SDXL_SPLIT,
    )
    assert still_t4.offload_policy == OFFLOAD_NONE
    monkeypatch.delenv(dm.SDXL_RESIDENT_TIER_ENV, raising = False)

    # Non-NVIDIA target never engages the calibrated one-slack U-Net tier.
    amd = types.SimpleNamespace(
        device = "cuda", backend = "cuda", vendor = "amd", supports_model_cpu_offload = True
    )
    amd_8g = plan_diffusion_memory(
        target = amd,
        device_memory = mem_8g,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **SDXL_SPLIT,
    )
    assert amd_8g.offload_policy == OFFLOAD_MODEL

    # Explicit fast on 8 GiB NVIDIA takes the calibrated resident U-Net tier (not slower than auto).
    fast_8g = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem_8g,
        runtime_headroom_mib = 8192,
        requested_mode = MEMORY_MODE_FAST,
        calibrated_activation = act,
        **SDXL_SPLIT,
    )
    assert fast_8g.offload_policy == OFFLOAD_GROUP
    assert fast_8g.stream_text_encoders is True and fast_8g.stream_transformer is False
    assert fast_8g.vae_tiling is True and fast_8g.estimates[dm.MEASURED_VAE_TILE_SIDE_KEY] == 512


def test_apply_memory_plan_passes_denoiser_unet_and_applies_512_vae_tile(monkeypatch):
    """A resident-U-Net group plan passes denoiser='unet' and shrinks VAE tiles to 512 px without falling back."""
    monkeypatch.delenv(dm.SDXL_RESIDENT_TIER_ENV, raising = False)
    monkeypatch.setattr(dm.sys, "platform", "linux")
    act = calibrated_image_activation("sdxl")
    mem_8g = DeviceMemory("cuda", "cuda", "discrete_vram", 7_300, 8 * GIB)
    plan = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem_8g,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **SDXL_SPLIT,
    )
    assert plan.offload_policy == OFFLOAD_GROUP and not plan.stream_transformer

    seen_group_kwargs = {}
    model_offload_called = []

    def fake_group_offload(pipe, device, logger, **kw):
        seen_group_kwargs.update(kw)
        return True

    monkeypatch.setattr(dm, "_apply_group_offload", fake_group_offload)

    class _FakeVae:
        tile_sample_min_size = 1024
        tile_latent_min_size = 128
        use_tiling = False

        def enable_tiling(self):
            self.use_tiling = True

    class _FakePipe:
        transformer = None
        unet = object()
        vae = _FakeVae()

        def enable_model_cpu_offload(self, device = None):
            model_offload_called.append(device)

    pipe = _FakePipe()
    policy, tiling = dm.apply_memory_plan(pipe, plan, device = "cuda:0")
    assert policy == OFFLOAD_GROUP
    assert tiling is True
    assert not model_offload_called
    assert seen_group_kwargs["denoiser"] == "unet"
    assert seen_group_kwargs["stream_transformer"] is False
    assert seen_group_kwargs["stream_text_encoders"] is True
    assert pipe.vae.tile_sample_min_size == 512
    assert pipe.vae.tile_latent_min_size == 64

    # Already smaller tile (256 px) is never enlarged.
    pipe.vae.tile_sample_min_size = 256
    pipe.vae.tile_latent_min_size = 32
    assert dm.apply_measured_vae_tile(pipe, plan) is None
    assert pipe.vae.tile_sample_min_size == 256

    # A tile-setting error stays non-fatal.
    class _BrokenVae:
        @property
        def tile_sample_min_size(self):
            raise RuntimeError("boom")

    assert dm.apply_measured_vae_tile(types.SimpleNamespace(vae = _BrokenVae()), plan) is None


def test_sdxl_resident_tier_generation_guard_agrees_with_one_slack(monkeypatch):
    monkeypatch.delenv(dm.SDXL_RESIDENT_TIER_ENV, raising = False)
    act = calibrated_image_activation("sdxl")
    # After loading U-Net (5056) + VAE (160) on 8 GiB with 7106 MiB free, ~1890 MiB remains free.
    free_after_load = 7_106 - 5_216
    mem = DeviceMemory("cuda", "cuda", "discrete_vram", free_after_load, 8 * GIB)
    verdict_1024 = dm.image_activation_verdict(
        device_memory = mem,
        width = 1024,
        height = 1024,
        family = "sdxl stabilityai/stable-diffusion-xl-base-1.0",
        vae_tile_side = 512,
        calibrated_placement = True,
        measured_activation = act,
    )
    assert verdict_1024.action in (dm.ACTIVATION_RUN, dm.ACTIVATION_TILE)
    assert verdict_1024.budget_mib == max(0, free_after_load - dm.calibrated_slack_mib(mem))


def test_resident_unet_second_encoder_failure_unwinds_and_falls_back_to_model_offload(monkeypatch):
    """If encoder 1 hooks install and encoder 2 fails on a resident U-Net, unwind encoder 1 and fall back to model offload."""
    import torch
    from diffusers import hooks as diffusers_hooks

    class _Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
            self.to_calls = []

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return self

    unet = _Mod()
    te1 = _Mod()
    te2 = _Mod()
    vae = _Mod()
    model_offload_called = []

    class _FakePipe:
        def __init__(self):
            self.transformer = None
            self.unet = unet
            self.text_encoder = te1
            self.text_encoder_2 = te2
            self.vae = vae
            self.components = {
                "unet": unet,
                "text_encoder": te1,
                "text_encoder_2": te2,
                "vae": vae,
            }

        def enable_model_cpu_offload(self, device = None):
            model_offload_called.append(device)

    calls = []

    def fake_apply_group_offloading(module, **kwargs):
        calls.append(module)
        if module is te2:
            raise RuntimeError("encoder 2 refused group offload")

    unwound = []

    def fake_unwind(
        pipe,
        snapshots,
        logger = None,
    ):
        unwound.append([m for m, _ in snapshots])
        return True

    monkeypatch.setattr(diffusers_hooks, "apply_group_offloading", fake_apply_group_offloading)
    monkeypatch.setattr(dm, "_unwind_group_offload", fake_unwind)
    monkeypatch.setattr(dm, "install_group_offload_buffer_restore", lambda: None)
    monkeypatch.setattr(dm, "install_group_offload_hooks_eager", lambda: None)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda d: False)
    monkeypatch.setattr(dm, "keep_cpu_weights_on_offload", lambda pipe, logger = None: None)
    monkeypatch.setattr(dm, "_defer_module_pins", lambda pipe, placement, logger = None: None)
    monkeypatch.setattr(dm.sys, "platform", "linux")

    act = calibrated_image_activation("sdxl")
    mem_8g = DeviceMemory("cuda", "cuda", "discrete_vram", 7_300, 8 * GIB)
    plan = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem_8g,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
        **SDXL_SPLIT,
    )
    pipe = _FakePipe()
    policy, _tiling = dm.apply_memory_plan(pipe, plan, device = "cuda:0")
    assert calls == [te1, te2]
    assert unwound, "installed encoder 1 hooks must be unwound before falling back"
    assert not te2.to_calls, "failed encoder 2 must never be moved resident onto GPU beside U-Net"
    assert policy == OFFLOAD_MODEL
    assert model_offload_called == ["cuda:0"]


def test_qwen_image_21_does_not_receive_measured_vae_tile_side():
    """Only calibrated resident_only (SDXL) plans emit MEASURED_VAE_TILE_SIDE_KEY."""
    act = calibrated_image_activation("qwen-image-2.1")
    mem = DeviceMemory("cuda", "cuda", "discrete_vram", 22 * GIB, 24 * GIB)
    plan = plan_diffusion_memory(
        target = _nvidia_target(),
        device_memory = mem,
        model_dense_mib = 18_000,
        companion_dense_mib = 8_000,
        text_encoder_dense_mib = 7_500,
        runtime_headroom_mib = 8192,
        calibrated_activation = act,
    )
    assert dm.MEASURED_VAE_TILE_SIDE_KEY not in plan.estimates
