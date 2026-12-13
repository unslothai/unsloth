# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Small-host dense denoiser placement from a Qwen-Image-2.1 Turbo load on a Kaggle T4 (15 GiB card, 29 GB host);
CPU only. The flat 8 GiB/MP reserve kept 3102 of the 13572 MiB fp16 DiT resident there (2755 MiB in whole groups),
so every step re-read ~11 GB through PCIe, about 5 GB of it from the memory-mapped file."""

from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm
from core.inference.diffusion import DiffusionBackend
import core.inference.diffusion_small_host as sh

# Loaded MiB from the Kaggle T4 server log (diffusion.small_host lines) and the flat plan's estimates.
QWEN21_LOADED = {
    "transformer": (13572, "dit"),
    "text_encoder": (15531, "text_encoder"),
    "vae": (645, "other"),
}
QWEN21_FLAT = dict(model_dense_mib = 30937, companion_dense_mib = 17366, text_encoder_dense_mib = 16721)
DIT, OTHER, WINDOW = 13572, 645, 1248
KAGGLE_T4 = (14806, 15360)  # free, total MiB: safe_device_budget_mib 12758 + the 2048 MiB reserve
MAIN_T4_RESIDENT = 3102
SEED_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_SMALL_HOST_DENSE"
ENVS = (
    SEED_ENV,
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION",
    "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT",
    "UNSLOTH_DIFFUSION_STREAMED_RESIDENCY",
)
# Card classes: (free, total) MiB at load.
CARDS = {
    "16gb": (15800, 16376),
    "24gb": (23900, 24564),
    "40gb": (40300, 40960),
    "80gb": (80900, 81920),
}


@pytest.fixture
def pipe(monkeypatch, tmp_path):
    for name in ENVS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_LEARNED_PEAKS_FILE", str(tmp_path / "peaks.json"))
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(QWEN21_LOADED))
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: False)
    monkeypatch.setattr(dm, "_stream_window_mib", lambda pipe: WINDOW)
    # transformer_quant none on a small host: stored bf16, memory-mapped, cast to fp16 per Linear
    p = types.SimpleNamespace(
        transformer = types.SimpleNamespace(dtype = torch.bfloat16), _unsloth_dense_tier_seeds = True
    )
    sh.mark(
        p,
        {
            "components": {
                "text_encoder": "anonymous host RAM, layerwise cast (15531 MiB)",
                "transformer": "memory-mapped bfloat16, layerwise cast to float16 (13569 MiB)",
                "vae": "converted",
            }
        },
    )
    return p


def _flat(free: int, total: int):
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", free, total)
    headroom = dm.estimate_image_runtime_mib(width = None, height = None, family = "qwen-image-2.1-turbo")
    assert headroom == 6963  # the flat estimate the T4 load logged
    return dm.plan_diffusion_memory(
        target = types.SimpleNamespace(supports_model_cpu_offload = True),
        device_memory = memory,
        runtime_headroom_mib = headroom,
        **QWEN21_FLAT,
    )


def _place(
    pipe,
    free: int,
    total: int,
    family: str = "qwen-image-2.1",
    speed_mode: str = "default",
):
    """The load's order: the small-host route's own placement, then the measured refinement."""
    log = logging.getLogger("test")
    plan = DiffusionBackend._small_host_plan(None, pipe, _flat(free, total), None, log)
    return plan, dm.refine_plan_from_loaded_weights(
        pipe, plan, family = family, speed_mode = speed_mode, logger = log
    )


def _resident(plan) -> int:
    if plan.offload_policy == dm.OFFLOAD_NONE or not plan.stream_transformer:
        return DIT
    return int(plan.resident_transformer_mib or 0)


def test_kaggle_t4_keeps_most_of_the_dense_dit_resident(pipe):
    flat, placed = _place(pipe, *KAGGLE_T4)
    assert flat.resident_transformer_mib == MAIN_T4_RESIDENT  # the small-host route's flat room
    resident = _resident(placed)
    # at least 2.5x the flat room: the streamed rest then fits the 5183 MiB of pinnable host RAM the load had
    assert resident >= 2.5 * MAIN_T4_RESIDENT
    assert DIT - resident <= 5183
    # and never past free memory: resident + VAE + its reserved peak (prefetch window included) + the slack
    headroom = placed.estimates["measured_runtime_headroom_mib"]
    slack = dm._resident_dit_slack_mib(placed.device_memory)
    assert headroom >= WINDOW + 750  # the measured 2006-2071 MiB held the 1248 MiB window
    assert resident + OTHER + headroom + slack <= KAGGLE_T4[0]
    assert placed.offload_policy == dm.OFFLOAD_GROUP and placed.stream_text_encoders
    assert (
        placed.stream_transformer
    )  # the whole fp16 DiT does not fit beside its activations on a T4


def test_the_t4_placement_is_sized_from_the_small_host_dense_seed(pipe):
    _, placed = _place(pipe, *KAGGLE_T4)
    seed = dm._small_host_dense_seed_mib("qwen-image-2.1", "default", DIT)
    assert seed is not None
    step = dm._MEASURED_PEAK_ROUND_MIB
    want = int(-(-(seed * dm._MEASURED_PEAK_MARGIN) // step) * step)
    assert placed.estimates["measured_runtime_headroom_mib"] == want
    assert placed.estimates["measured_small_host_dense"] is True
    slack = dm._resident_dit_slack_mib(placed.device_memory)
    assert placed.resident_transformer_mib == min(DIT, KAGGLE_T4[0] - slack - OTHER - want)
    # the 25 groups (9411 MiB) the Kaggle / Colab T4 runs kept
    assert 9411 <= placed.resident_transformer_mib < 9411 + 377
    assert not placed.resident_text_encoder_mib  # the encoders keep streaming


def test_a_returning_load_keeps_the_placement_after_its_learned_peak(pipe):
    from core.inference import diffusion_measured_peaks as peaks

    _, first = _place(pipe, *KAGGLE_T4)
    quant = pipe._unsloth_peak_identity[1]
    # what the T4 renders recorded (streamed scale: the prefetch window included)
    assert peaks.record(
        family = "qwen-image-2.1",
        quant = quant,
        speed_mode = "default",
        width = 1024,
        height = 1024,
        peak_mib = 2071,
        device_name = None,
    )
    _, again = _place(pipe, *KAGGLE_T4)
    assert again.resident_transformer_mib == first.resident_transformer_mib
    # a learned peak above the seed still lowers it
    assert peaks.record(
        family = "qwen-image-2.1",
        quant = quant,
        speed_mode = "default",
        width = 1024,
        height = 1024,
        peak_mib = 4000,
        device_name = None,
    )
    _, higher = _place(pipe, *KAGGLE_T4)
    assert higher.resident_transformer_mib < first.resident_transformer_mib


def test_the_request_guard_streams_groups_only_past_the_seed(pipe):
    _, placed = _place(pipe, *KAGGLE_T4)
    reserve = [None] * (dm.MEASURED_RESERVE_SMALL_HOST_DENSE_INDEX + 1)
    reserve[:5] = [
        placed.estimates["measured_runtime_headroom_mib"],
        "qwen-image-2.1",
        "default",
        DIT,
        2,
    ]
    reserve[8] = placed.estimates["measured_static_seed"]
    reserve[dm.MEASURED_RESERVE_SMALL_HOST_DENSE_INDEX] = placed.estimates[
        "measured_small_host_dense"
    ]
    pipe._unsloth_measured_reserve = tuple(reserve)
    assert dm.measured_request_extra_mib(pipe, width = 1024, height = 1024) == 0
    assert dm.measured_request_extra_mib(pipe, width = 1024, height = 1024, batch_size = 2) > 0
    assert dm.measured_request_extra_mib(pipe, width = 1536, height = 1536) > 0


def test_the_load_stores_the_flag_in_the_reserve():
    src = (__import__("pathlib").Path(dm.__file__).parent / "diffusion.py").read_text(
        encoding = "utf-8"
    )
    assert 'plan.estimates.get("measured_small_host_dense", False),' in src


def test_kill_switch_restores_the_flat_room(pipe, monkeypatch):
    monkeypatch.setenv(SEED_ENV, "0")
    flat, placed = _place(pipe, *KAGGLE_T4)
    assert placed is flat
    assert placed.resident_transformer_mib == MAIN_T4_RESIDENT


def test_other_families_and_routes_keep_the_flat_room(pipe):
    flat, placed = _place(pipe, *KAGGLE_T4, family = "flux.2-klein")
    assert placed is flat
    # an int8 small-host DiT and a load off the small-host route are not this seed's
    sh.mark(pipe, {"components": {"transformer": "int8 weights (6900 MiB, 400 linears)"}})
    assert not dm._small_host_mapped_denoiser(pipe)
    off_route = types.SimpleNamespace(transformer = pipe.transformer)
    assert not dm._small_host_mapped_denoiser(off_route)
    # unmeasured speed tiers and a larger DiT than the seed covers
    assert dm._small_host_dense_seed_mib("qwen-image-2.1", "max", DIT) is None
    assert dm._small_host_dense_seed_mib("qwen-image-2.1", "default", 20000) is None
    assert dm._small_host_dense_seed_mib("qwen-image", "default", DIT) is None


@pytest.mark.parametrize("card", sorted(CARDS))
def test_card_classes_never_lose_residency_and_stay_within_free(pipe, monkeypatch, card):
    free, total = CARDS[card]
    _, head = _place(pipe, free, total)
    monkeypatch.setenv(SEED_ENV, "0")
    _, main = _place(pipe, free, total)
    assert _resident(head) >= _resident(main)
    if _resident(main) >= DIT:
        # 40 / 80 GB: the flat plan already keeps the DiT resident; nothing changes
        assert head == main
        return
    headroom = head.estimates["measured_runtime_headroom_mib"]
    if head.estimates.get("stream_window_mib") is not None:
        # partial: free less the slack, the VAE and the reserved peak (prefetch window included)
        slack = dm._resident_dit_slack_mib(head.device_memory)
        assert _resident(head) + OTHER + headroom + slack <= free
    else:
        # the whole DiT fits the planner's own budget beside its reserved peak and base overhead
        budget = head.estimates["safe_device_budget_mib"]
        resident = _resident(head) + int(head.resident_text_encoder_mib or 0) + OTHER
        assert resident + headroom + dm.DEFAULT_BASE_OVERHEAD_MIB <= budget


def test_large_cards_keep_the_resident_dit(pipe, monkeypatch):
    for card in ("40gb", "80gb"):
        _, placed = _place(pipe, *CARDS[card])
        monkeypatch.setenv(SEED_ENV, "0")
        _, main = _place(pipe, *CARDS[card])
        monkeypatch.delenv(SEED_ENV)
        assert placed == main and _resident(placed) == DIT
        assert not placed.estimates.get("measured_small_host_dense")


def test_a_mapped_small_host_denoiser_never_replays_its_streamed_groups_from_a_graph(monkeypatch):
    import core.inference.diffusion_offload_prefetch as op

    monkeypatch.setattr(op, "module_prefetcher", lambda module: object())
    mapped = torch.nn.Linear(2, 2)
    mapped._unsloth_small_host_mapped = True
    assert "small-host" in (op.capture_refusal(mapped) or "")
    src = (__import__("pathlib").Path(dm.__file__).parent / "diffusion.py").read_text(
        encoding = "utf-8"
    )
    assert "module._unsloth_small_host_mapped = True" in src


def test_an_unmeasured_attention_target_keeps_the_flat_room(pipe):
    # math-only SDPA / ROCm: the seed was measured with sub-quadratic attention on NVIDIA only
    pipe._unsloth_dense_tier_seeds = False
    flat, placed = _place(pipe, *KAGGLE_T4)
    assert _resident(placed) == _resident(flat) < 7755
    assert not placed.estimates.get("measured_small_host_dense")


def test_the_images_page_auto_speed_on_a_t4_resolves_off():
    from core.inference.diffusion_speed import (
        SPEED_OFF,
        fp16_compile_explicit_only,
        resolve_speed_mode,
    )

    # the Images page sends no speed_mode for Auto; a dense fp16 load never promotes it (no compile on fp16 unasked)
    assert resolve_speed_mode(None, is_gguf = False) == SPEED_OFF
    assert fp16_compile_explicit_only(types.SimpleNamespace(dtype = torch.float16))


# learned whole-render peaks per uncompiled tier on a Colab T4 (Qwen-Image-2.1 Turbo fp16, 8 steps, 1024x1024)
T4_LEARNED = {"off": 3189, "eager": 1846}


@pytest.mark.parametrize("speed_mode", sorted(T4_LEARNED))
def test_the_t4_placement_holds_on_the_uncompiled_tiers(pipe, speed_mode):
    """Auto on a T4 loads as ``off`` (and Eager as ``eager``): sized from their own seed, not the flat room."""
    from core.inference import diffusion_measured_peaks as peaks

    flat, placed = _place(pipe, *KAGGLE_T4, speed_mode = speed_mode)
    assert flat.resident_transformer_mib == MAIN_T4_RESIDENT
    assert placed.estimates["measured_small_host_dense"] is True
    seed = dm._small_host_dense_seed_mib("qwen-image-2.1", speed_mode, DIT)
    assert seed >= T4_LEARNED[speed_mode]  # the seed covers what this tier recorded
    step = dm._MEASURED_PEAK_ROUND_MIB
    want = int(-(-(seed * dm._MEASURED_PEAK_MARGIN) // step) * step)
    headroom = placed.estimates["measured_runtime_headroom_mib"]
    assert headroom == want
    slack = dm._resident_dit_slack_mib(placed.device_memory)
    assert placed.resident_transformer_mib == min(DIT, KAGGLE_T4[0] - slack - OTHER - want)
    assert placed.resident_transformer_mib >= 2.5 * MAIN_T4_RESIDENT
    assert (
        DIT - placed.resident_transformer_mib <= 5183
    )  # the streamed rest fits the pinnable host RAM
    # a returning load, after render 1 recorded this tier's peak, keeps the same placement
    assert peaks.record(
        family = "qwen-image-2.1",
        quant = pipe._unsloth_peak_identity[1],
        speed_mode = speed_mode,
        width = 1024,
        height = 1024,
        peak_mib = T4_LEARNED[speed_mode],
        device_name = None,
    )
    _, again = _place(pipe, *KAGGLE_T4, speed_mode = speed_mode)
    assert again.resident_transformer_mib == placed.resident_transformer_mib
    # the request guard reads the same seed on this tier: a 1024x1024 image releases nothing
    reserve = [None] * (dm.MEASURED_RESERVE_SMALL_HOST_DENSE_INDEX + 1)
    reserve[:5] = [headroom, "qwen-image-2.1", speed_mode, DIT, 2]
    reserve[8] = placed.estimates["measured_static_seed"]
    reserve[dm.MEASURED_RESERVE_SMALL_HOST_DENSE_INDEX] = True
    pipe._unsloth_measured_reserve = tuple(reserve)
    assert dm.measured_request_extra_mib(pipe, width = 1024, height = 1024) == 0
    assert dm.measured_request_extra_mib(pipe, width = 1536, height = 1536) > 0
