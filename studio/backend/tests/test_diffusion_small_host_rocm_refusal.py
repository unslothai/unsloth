# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete ROCm loads the small-host route cannot take are refused up front when the dense load does not fit host
RAM (Z-Image Turbo on a 32 GB W6800 under a 15 GiB cgroup was OOM-killed in load); CPU only, host RAM mocked."""

from __future__ import annotations

import types

import pytest
import torch

import core.inference.diffusion_small_host as sh

# Tongyi-MAI/Z-Image-Turbo as stored: a float32 DiT, a bfloat16 Qwen3 encoder, a small float32 VAE.
ZIMAGE = {
    "transformer": sh.StoredComponent("transformer", 23470, "float32"),
    "text_encoder": sh.StoredComponent("text_encoder", 7672, "bfloat16", 0, "transformers"),
    "vae": sh.StoredComponent("vae", 160, "float32"),
}
FLUX1 = {
    "transformer": sh.StoredComponent("transformer", 22700, "bfloat16"),
    "text_encoder_2": sh.StoredComponent("text_encoder_2", 9083, "bfloat16"),
    "text_encoder": sh.StoredComponent("text_encoder", 235, "float32"),
    "vae": sh.StoredComponent("vae", 160, "float32"),
}
# the W6800 pod: cgroup v2 memory.max 15 GiB, 14138 MiB usable when the load started
POD_TOTAL, POD_AVAILABLE = 15360, 14138
BIG_TOTAL, BIG_AVAILABLE = 128 * 1024, 120 * 1024


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (sh.SMALL_HOST_ENV, sh.HOST_RAM_CHECK_ENV, sh.HOST_RAM_LIMIT_ENV):
        monkeypatch.delenv(name, raising = False)


def _decide(comps, dtype, total, available, **kw):
    return sh.decide_small_host(
        comps,
        dtype,
        device = "rocm",
        host_total_mib = total,
        host_available_mib = available,
        **kw,
    )


def test_discrete_rocm_fp16_zimage_on_a_15gib_cgroup_is_refused():
    d = _decide(ZIMAGE, torch.float16, POD_TOTAL, POD_AVAILABLE, refuse_when_ineligible = True)
    assert not d.engaged
    assert d.refuse is not None and d.refuse.startswith("Not enough system RAM to load this model")
    assert sh.HOST_RAM_CHECK_ENV in d.refuse
    # float32 DiT halves, bfloat16 encoder converts: (23470 / 2 + 7672) * 1.15
    assert d.dense_host_mib == int((23470 / 2 + 7672) * 1.15)
    assert d.reason.startswith("not a CUDA load; dense float16 load needs")


def test_discrete_rocm_bf16_prices_only_the_float32_dit():
    d = _decide(ZIMAGE, torch.bfloat16, POD_TOTAL, POD_AVAILABLE, refuse_when_ineligible = True)
    assert d.refuse is not None and d.dense_host_mib == int(23470 / 2 * 1.15)
    # a bfloat16 model reads as stored at bfloat16: nothing converts, nothing to refuse
    d = _decide(FLUX1, torch.bfloat16, POD_TOTAL, 4096, refuse_when_ineligible = True)
    assert d.refuse is None and d.dense_host_mib == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_enough_host_ram_is_unchanged(dtype):
    d = _decide(ZIMAGE, dtype, BIG_TOTAL, BIG_AVAILABLE, refuse_when_ineligible = True)
    assert not d.engaged and d.refuse is None and d.reason == "not a CUDA load"


def test_unreadable_host_ram_makes_no_claim():
    d = _decide(ZIMAGE, torch.float16, None, None, refuse_when_ineligible = True)
    assert not d.engaged and d.refuse is None


def test_without_the_flag_rocm_keeps_the_old_answer():
    d = _decide(ZIMAGE, torch.float16, POD_TOTAL, POD_AVAILABLE)
    assert d == sh.SmallHostDecision(False, "not a CUDA load")


@pytest.mark.parametrize("env, value", [(sh.HOST_RAM_CHECK_ENV, "0"), (sh.SMALL_HOST_ENV, "0")])
def test_kill_switches_disable_the_refusal(monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    d = _decide(ZIMAGE, torch.float16, POD_TOTAL, POD_AVAILABLE, refuse_when_ineligible = True)
    assert not d.engaged and d.refuse is None


def test_cuda_fp16_still_routes_and_cuda_bf16_still_skips():
    d = sh.decide_small_host(
        ZIMAGE,
        torch.float16,
        device = "cuda",
        host_total_mib = POD_TOTAL,
        host_available_mib = POD_AVAILABLE,
    )
    assert d.engaged and d.refuse is None
    d = sh.decide_small_host(
        ZIMAGE,
        torch.bfloat16,
        device = "cuda",
        host_total_mib = POD_TOTAL,
        host_available_mib = POD_AVAILABLE,
    )
    assert d == sh.SmallHostDecision(False, "compute dtype bfloat16 needs no conversion")


def test_dense_load_fits_float16_pricing_is_unchanged():
    fits, dense = sh.dense_load_fits(
        FLUX1, torch.float16, host_total_mib = BIG_TOTAL, host_available_mib = BIG_AVAILABLE
    )
    assert fits is True and dense == int((22700 + 9083) * 1.15)


def _pipeline_decision(
    monkeypatch,
    tmp_path,
    backend,
    integrated,
    available,
    variant = None,
    cast_cached = (),
):
    from core.inference import diffusion as dif

    records = []

    class _LogSpy:
        def info(self, event, *args):
            records.append(event % args if args else event)

    monkeypatch.setattr(dif, "host_ram_mib", lambda: (POD_TOTAL, available))
    monkeypatch.setattr(dif, "host_commit_mib", lambda: None)
    monkeypatch.setattr(dif, "pread_available", lambda: False)
    monkeypatch.setattr(dif, "stored_components", lambda snapshot: dict(ZIMAGE))
    monkeypatch.setattr(dif, "rocm_is_integrated", lambda device = None: integrated, raising = False)
    monkeypatch.setattr(dif, "logger", _LogSpy())
    target = types.SimpleNamespace(device = "cuda", backend = backend, torch_device = "cuda")
    return (
        dif.DiffusionBackend()._small_host_decision(
            str(tmp_path),
            {},
            target,
            torch.float16,
            lora_active = False,
            variant = variant,
            cast_cached = cast_cached,
        ),
        records,
    )


def test_pipeline_load_on_a_discrete_rocm_card_raises_the_refusal(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match = "Not enough system RAM to load this model"):
        _pipeline_decision(monkeypatch, tmp_path, "rocm", False, POD_AVAILABLE)


def test_pipeline_load_on_a_discrete_rocm_card_with_room_loads_as_before(monkeypatch, tmp_path):
    d, records = _pipeline_decision(monkeypatch, tmp_path, "rocm", False, BIG_AVAILABLE)
    assert d == sh.SmallHostDecision(False, "not a CUDA load", dense_host_mib = d.dense_host_mib)
    assert not d.engaged and d.refuse is None and records == []


def test_pipeline_load_on_a_rocm_apu_is_left_to_the_unified_planner(monkeypatch, tmp_path):
    d, records = _pipeline_decision(monkeypatch, tmp_path, "rocm", True, POD_AVAILABLE)
    assert d == sh.SmallHostDecision(False, "not a CUDA load") and records == []


def test_pipeline_load_of_a_selected_fp16_variant_is_not_refused(monkeypatch, tmp_path):
    d, _ = _pipeline_decision(monkeypatch, tmp_path, "rocm", False, POD_AVAILABLE, variant = "fp16")
    assert d == sh.SmallHostDecision(False, "not a CUDA load")


def test_pipeline_load_with_a_cast_cached_dit_prices_only_the_encoder(monkeypatch, tmp_path):
    d, _ = _pipeline_decision(
        monkeypatch, tmp_path, "rocm", False, POD_AVAILABLE, cast_cached = ("transformer",)
    )
    assert d.refuse is None and d.dense_host_mib == int(7672 * 1.15)


@pytest.mark.parametrize("integrated, fetches", [(False, 1), (True, 0)])
def test_a_cold_discrete_rocm_load_downloads_first_so_it_can_be_refused(
    monkeypatch, tmp_path, integrated, fetches
):
    from core.inference import diffusion as dif

    calls = []
    monkeypatch.setattr(
        dif, "resolve_snapshot_dir", lambda source, _: tmp_path if source == tmp_path else None
    )
    monkeypatch.setattr(dif, "host_ram_mib", lambda: (POD_TOTAL, POD_AVAILABLE))
    monkeypatch.setattr(dif, "host_commit_mib", lambda: None)
    monkeypatch.setattr(dif, "pread_available", lambda: False)
    monkeypatch.setattr(dif, "stored_components", lambda snapshot: dict(ZIMAGE))
    monkeypatch.setattr(dif, "rocm_is_integrated", lambda device = None: integrated, raising = False)
    target = types.SimpleNamespace(device = "cuda", backend = "rocm", torch_device = "cuda")

    def decide():
        return dif.DiffusionBackend()._small_host_decision(
            "org/uncached-model",
            {},
            target,
            torch.float16,
            lora_active = False,
            fetch = lambda: calls.append(1) or tmp_path,
        )

    if fetches:
        with pytest.raises(RuntimeError, match = "Not enough system RAM to load this model"):
            decide()
    else:
        decide()
    assert len(calls) == fetches


@pytest.mark.parametrize("env", [sh.HOST_RAM_CHECK_ENV, sh.SMALL_HOST_ENV])
def test_a_cold_discrete_rocm_load_with_the_check_off_does_not_download_first(
    monkeypatch, tmp_path, env
):
    from core.inference import diffusion as dif

    calls = []
    monkeypatch.setenv(env, "0")
    monkeypatch.setattr(dif, "resolve_snapshot_dir", lambda source, _: None)
    monkeypatch.setattr(dif, "host_ram_mib", lambda: (POD_TOTAL, POD_AVAILABLE))
    monkeypatch.setattr(dif, "rocm_is_integrated", lambda device = None: False, raising = False)
    target = types.SimpleNamespace(device = "cuda", backend = "rocm", torch_device = "cuda")
    assert (
        dif.DiffusionBackend()._small_host_decision(
            "org/uncached-model",
            {},
            target,
            torch.float16,
            lora_active = False,
            fetch = lambda: calls.append(1),
        )
        is None
    )
    assert calls == []
