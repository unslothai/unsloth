# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A first Qwen-Image-2.1-Turbo load on a 32 GB R9700 (gfx1201) streamed its 9 GB int8 text encoder on every request
(about 100 s per image) until a render recorded a peak; the next process kept it resident and ran 5.3 s per image.
The numbers are the ones those two loads logged. CPU only."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_layer_split_plan as lsp  # noqa: E402
import core.inference.diffusion_memory as dm  # noqa: E402

# measured-activation placement of process 2: "the 6949 MiB transformer is resident ... 8917 MiB of the 8917 MiB
# encoders stay resident (measured peak 9472 MiB)"; the VAE is the companion share outside the encoder (10680 - 9345)
R9700_LOADED = {
    "transformer": (6949, "dit"),
    "text_encoder": (8917, "text_encoder"),
    "vae": (1335, "other"),
}
R9700_BUDGET = 30508
LEARNED_PEAK = 8136  # "learned activation peak 8136 MiB recorded" by process 1
PLACED_HEADROOM = 9472  # 8136 x 1.15, rounded up: the "measured peak" process 2 placed from
KILL_SWITCH = "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"
ENVS = (
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION",
    "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_DENSE",
    "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT",
    KILL_SWITCH,
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    import core.inference.diffusion_measured_peaks as mp

    for name in ENVS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(mp.LEARNED_PEAKS_FILE_ENV, str(tmp_path / "peaks.json"))
    monkeypatch.delenv(mp.LEARNED_PEAKS_ENV, raising = False)
    mp._cache.update(path = None, mtime = None, data = None)
    monkeypatch.setattr(mp, "current_device_name", lambda: "AMD Radeon AI PRO R9700", raising = False)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(R9700_LOADED))
    # the native int8 W8A8 build: int8 codes in buffers (no int8 parameters, so not "packed"), bf16 compute
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: False)
    monkeypatch.setattr(dm, "_denoiser_compute_bytes", lambda pipe: None)
    monkeypatch.setattr(dm, "denoiser_quant_label", lambda pipe: "dense:bfloat16")
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    return mp


class _NativeLinear(torch.nn.Module):
    """Stands in for diffusion_native_quant's native Linear: int8 codes and a scale as buffers."""

    def __init__(self, int8 = True):
        super().__init__()
        self.register_buffer(
            "weight_q", torch.zeros(4, 4, dtype = torch.int8 if int8 else torch.bfloat16)
        )
        self.register_buffer("weight_scale", torch.ones(4, 1))


class _Transformer(torch.nn.Module):
    def __init__(self, int8 = True):
        super().__init__()
        self.proj = _NativeLinear(int8)
        self.norm = torch.nn.LayerNorm(4).to(torch.bfloat16)

    @property
    def dtype(self):
        return torch.bfloat16


def _pipe(seeded = True, int8 = True):
    return types.SimpleNamespace(
        transformer = _Transformer(int8), _unsloth_rocm_native_int8_seed = seeded
    )


def _plan():
    """The flat plan both processes logged: group offload, int8 transformer resident, encoders streamed."""
    memory = dm.DeviceMemory("rocm", "cuda", "discrete_vram", R9700_BUDGET + 2048, 32624)
    return dm.MemoryPlan(
        requested_mode = dm.MEMORY_MODE_AUTO,
        offload_policy = dm.OFFLOAD_GROUP,
        vae_tiling = False,
        vae_slicing = True,
        device_memory = memory,
        estimates = {
            "safe_device_budget_mib": R9700_BUDGET,
            "base_overhead_mib": 2048,
            "text_encoder_dense_mib": 9345,
        },
        stream_text_encoders = True,
        stream_transformer = False,
    )


def _refine(
    pipe,
    speed = "default",
    family = "qwen-image-2.1",
):
    return dm.refine_plan_from_loaded_weights(pipe, _plan(), family = family, speed_mode = speed)


def _rocm_target(**kw):
    return types.SimpleNamespace(
        **{"device": "cuda", "backend": "rocm", "vendor": "amd", "ordinal": 0, **kw}
    )


def test_a_fresh_r9700_load_keeps_the_int8_text_encoder_resident(store):
    fresh = _refine(_pipe())
    assert fresh.estimates["measured_runtime_headroom_mib"] == PLACED_HEADROOM
    assert fresh.estimates["measured_rocm_native_int8"] is True
    assert fresh.resident_text_encoder_mib == 8917
    assert fresh.offload_policy == dm.OFFLOAD_GROUP and not fresh.stream_transformer


def test_the_fresh_plan_matches_the_second_process(store):
    fresh = _refine(_pipe())
    store.record(
        family = "qwen-image-2.1",
        quant = "dense:bfloat16",
        speed_mode = "default",
        width = 1024,
        height = 1024,
        peak_mib = LEARNED_PEAK,
    )
    for seeded in (False, True):
        returning = _refine(_pipe(seeded))
        assert returning.estimates["measured_runtime_headroom_mib"] == PLACED_HEADROOM
        assert returning.resident_text_encoder_mib == fresh.resident_text_encoder_mib == 8917


def test_unseeded_loads_unmeasured_tiers_and_families_keep_the_flat_plan(store, monkeypatch):
    assert _refine(_pipe(seeded = False)).resident_text_encoder_mib is None
    assert _refine(_pipe(int8 = False)).resident_text_encoder_mib is None
    assert not dm._pipe_denoisers_hold_packed(
        _pipe()
    )  # the real build is invisible to the packed check
    for speed in ("max", "off", "eager"):
        assert _refine(_pipe(), speed = speed).resident_text_encoder_mib is None
    assert _refine(_pipe(), family = "flux.3-klein").resident_text_encoder_mib is None
    monkeypatch.setenv(KILL_SWITCH, "0")
    assert _refine(_pipe()).resident_text_encoder_mib is None


def test_the_request_guard_reads_the_seed_from_the_reserve(store):
    fresh = _refine(_pipe())
    pipe = _pipe()
    pipe._unsloth_measured_reserve = (
        fresh.estimates["measured_runtime_headroom_mib"],
        "qwen-image-2.1",
        "default",
        fresh.estimates.get("measured_dense_transformer_mib"),
        fresh.estimates.get("measured_compute_bytes"),
        fresh.estimates.get("measured_learned_peak_mib"),
        fresh.estimates.get("measured_learned_peak_pixels"),
        fresh.estimates.get("measured_learned_peak_quadratic"),
        fresh.estimates.get("measured_static_seed", True),
        fresh.estimates.get("measured_learned_cfg_off", False),
        fresh.estimates.get("measured_dense_bf16", False),
        fresh.estimates.get("measured_small_host_int8", False),
        False,
        None,
        None,
        fresh.estimates.get("measured_small_host_dense", False),
        fresh.estimates.get("measured_rocm_native_int8", False),
    )
    # a same-size request releases nothing; a 2048^2 one is priced from the seed, not the flat estimate
    assert dm.measured_request_extra_mib(pipe, width = 1024, height = 1024) == 0
    big = dm.measured_request_extra_mib(pipe, width = 2048, height = 2048)
    assert 0 < big < dm.estimate_image_runtime_mib(width = 2048, height = 2048, family = "qwen-image-2.1")


def test_only_a_discrete_rocm_card_seeds(store, monkeypatch):
    from core.inference.diffusion_rocm_discrete import rocm_native_int8_seed_ok

    fam = types.SimpleNamespace(name = "qwen-image-2.1")
    assert rocm_native_int8_seed_ok(fam, _rocm_target()) is True
    assert (
        rocm_native_int8_seed_ok(types.SimpleNamespace(name = "flux.3-klein"), _rocm_target())
        is False
    )
    nvidia = _rocm_target(backend = "cuda", vendor = "nvidia")
    assert rocm_native_int8_seed_ok(fam, nvidia) is False
    for unified in (True, None):
        monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal, u = unified: u)
        assert rocm_native_int8_seed_ok(fam, _rocm_target()) is False
    monkeypatch.setattr(lsp, "_rocm_card_unified", lambda ordinal: False)
    monkeypatch.setenv(KILL_SWITCH, "0")
    assert rocm_native_int8_seed_ok(fam, _rocm_target()) is False
