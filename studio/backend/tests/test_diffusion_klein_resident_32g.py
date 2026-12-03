# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.2 klein 4B bf16 stays all-resident on a 32 GB card instead of streaming its text encoder per prompt.

Klein's references are unpriced, so the load never reads its measured activation table and plans from the flat
8 GiB estimate. On an RTX 5090 (budget 28,943 MiB) the flat resident need is 25,498 MiB: it fits the budget but not
the 85% slack (24,601), so auto streamed the 7.6 GB Qwen3 encoder from host RAM on every new prompt (encode 0.25 s vs
0.06 s resident, Studio 0.97x ComfyUI optimized at one user). The measured table now lifts that pick to all-resident
when the flat estimate (what a reference request is sized from) still fits the budget. CPU only.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest

import core.inference.diffusion_memory as dm
from core.inference.diffusion_memory import (
    OFFLOAD_GROUP,
    OFFLOAD_MODEL,
    OFFLOAD_NONE,
    DeviceMemory,
    calibrated_image_activation,
    plan_diffusion_memory,
)

# Studio's own load line on the RTX 5090 (Windows 11, torch 2.13, unsloth 237883355f), FLUX.2 klein 4B bf16.
KLEIN4B_BF16 = dict(
    model_dense_mib = 15_258,
    companion_dense_mib = 7_820,
    text_encoder_dense_mib = 7_629,
    runtime_headroom_mib = 8_192,
    base_overhead_mib = 2_048,
)
# free / total giving the 5090's recorded safe budget (28,943 MiB) under the planner's reserve.
RTX5090 = (30_991, 32_607)


def _target():
    return types.SimpleNamespace(device = "cuda", backend = "cuda", supports_model_cpu_offload = True)


def _plan(
    free,
    total,
    *,
    activation = True,
    mode = None,
    explicit = False,
    unified = False,
    **over,
):
    kind = "unified_memory" if unified else "discrete_vram"
    sizes = {**KLEIN4B_BF16, **over}
    return plan_diffusion_memory(
        target = _target(),
        device_memory = DeviceMemory("cuda", "cuda", kind, free, total),
        requested_mode = mode,
        explicit_offload = explicit,
        unpriced_reference_activation = (
            calibrated_image_activation("flux.2-klein", max_speed = True) if activation else None
        ),
        **sizes,
    )


def test_budget_anchor_matches_the_5090_load_line():
    assert (
        dm._safe_device_budget_mib(DeviceMemory("cuda", "cuda", "discrete_vram", *RTX5090))
        == 28_943
    )


def test_5090_flat_plan_streams_the_text_encoder_without_the_table():
    plan = _plan(*RTX5090, activation = False)
    assert plan.offload_policy == OFFLOAD_GROUP
    assert plan.stream_text_encoders is True
    assert plan.stream_transformer is False


def test_5090_klein_bf16_stays_all_resident_with_the_measured_table():
    plan = _plan(*RTX5090)
    assert plan.offload_policy == OFFLOAD_NONE
    assert plan.stream_text_encoders is False
    assert plan.vae_tiling is False and plan.vae_slicing is False
    assert plan.estimates["unpriced_reference_measured_mib"] == 15_258 + 3_212 + 2_048
    assert any("reference" in r for r in plan.reasons)


@pytest.mark.parametrize(
    "free,total",
    [
        (14_000, 16_384),  # 16 GB
        (18_000, 20_480),  # 20 GB
        (22_500, 24_564),  # 24 GB (4090 / L4 class)
        (
            25_000,
            32_607,
        ),  # 32 GB card with 7.6 GB held by another app: flat no longer fits the budget
        (39_500, 40_960),  # A100-40
        (46_000, 49_140),  # 48 GB
        (80_000, 81_920),  # A100-80 / H100
        (97_000, 97_887),  # RTX PRO 6000 (G4)
    ],
)
def test_every_other_card_keeps_its_plan(free, total):
    before = _plan(free, total, activation = False)
    after = _plan(free, total)
    assert (after.offload_policy, after.stream_text_encoders, after.stream_transformer) == (
        before.offload_policy,
        before.stream_text_encoders,
        before.stream_transformer,
    )
    assert after.vae_tiling == before.vae_tiling and after.vae_slicing == before.vae_slicing


def test_measured_table_too_big_for_the_slack_keeps_the_flat_pick():
    # a 9B-class denoiser: flat fits the budget, measured need over 85% of it
    plan = _plan(*RTX5090, model_dense_mib = 21_000, runtime_headroom_mib = 2_000)
    flat = _plan(*RTX5090, activation = False, model_dense_mib = 21_000, runtime_headroom_mib = 2_000)
    assert plan.offload_policy == flat.offload_policy
    assert plan.stream_text_encoders == flat.stream_text_encoders


@pytest.mark.parametrize("mode", ["balanced", "low_vram"])
def test_explicit_modes_are_untouched(mode):
    assert (
        _plan(*RTX5090, mode = mode).offload_policy
        == _plan(*RTX5090, mode = mode, activation = False).offload_policy
        == OFFLOAD_GROUP
    )


def test_legacy_cpu_offload_still_overrides():
    assert _plan(*RTX5090, explicit = True).offload_policy == OFFLOAD_MODEL


def test_unified_memory_is_untouched():
    plan = _plan(*RTX5090, unified = True)
    assert plan.offload_policy == OFFLOAD_NONE
    assert "unpriced_reference_measured_mib" not in plan.estimates


def test_loader_activation_only_for_unpriced_reference_families(monkeypatch):
    import core.inference.diffusion as d
    from core.inference.diffusion_families import detect_family

    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target: True)
    nvidia = types.SimpleNamespace(backend = "cuda", vendor = "nvidia")
    klein = detect_family("black-forest-labs/FLUX.2-klein-4B")
    assert d._references_unpriced(klein)
    assert d._calibrated_activation(klein, nvidia) is None
    assert d._unpriced_reference_activation(klein, nvidia) is not None
    # priced families keep the ordinary calibrated path, never this one
    flux3 = detect_family("black-forest-labs/flux-3-image-klein")
    assert not d._references_unpriced(flux3)
    assert d._unpriced_reference_activation(flux3, nvidia) is None
    # only where the table was measured
    rocm = types.SimpleNamespace(backend = "cuda", vendor = "amd")
    assert d._unpriced_reference_activation(klein, rocm) is None
    monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda target: False)
    assert d._unpriced_reference_activation(klein, nvidia) is None


def test_image_load_plan_passes_the_unpriced_reference_activation():
    src = (Path(dm.__file__).parent / "diffusion.py").read_text(encoding = "utf-8")
    at = src.index("            return plan_diffusion_memory(\n                target = target,")
    window = src[at : at + 1200]
    assert "unpriced_reference_activation = _unpriced_reference_activation(fam, target)" in window
