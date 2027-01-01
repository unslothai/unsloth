# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image offers lead with GGUF whenever the first PyTorch build is refused for system RAM or Windows commit."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import psutil
import pytest

torch = pytest.importorskip("torch")

BACKEND = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for _entry in (str(BACKEND), str(TESTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import test_diffusion_pipeline_prequant as loads  # noqa: E402
from test_staged_torchao_stream import host  # noqa: E402, F401

from core.inference import (  # noqa: E402
    diffusion,
    diffusion_component_sizes,
    diffusion_families,
    diffusion_fast_load,
    diffusion_fp16_guard,
    diffusion_fp16_hosted_int8,
    diffusion_memory,
    diffusion_minimax_h3_image,
    diffusion_prequant,
    diffusion_small_host,
    diffusion_speed,
    diffusion_te_prequant,
    diffusion_transformer_quant as tq,
    diffusion_windows_room,
    llama_cpp,
    media_offers,
    video,
    video_minimax_h3,
)
from core.inference.diffusion import DiffusionBackend  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from utils import host_memory  # noqa: E402

FAST, GGUF, FULL = media_offers.FAST_FP8, media_offers.GGUF, media_offers.FULL
KLEIN = "black-forest-labs/FLUX.2-klein-4B"
ZIMAGE = "Tongyi-MAI/Z-Image-Turbo"


def _target(backend: str = "cuda", dtype = torch.bfloat16) -> DiffusionDeviceTarget:
    device = backend if backend in ("cpu", "mps") else "cuda"
    return DiffusionDeviceTarget(
        device = device,
        dtype = dtype,
        backend = backend,
        vendor = None,
        supports_model_cpu_offload = device == "cuda",
        supports_default_torch_compile = backend == "cuda",
        supports_pinned_transfer = backend == "cuda",
    )


def _offers(target):
    return {
        model: row["offers"] for row in media_offers.media_offers(target) for model in row["models"]
    }


def _in_8_bits(target):
    return {
        model
        for row in media_offers.media_offers(target)
        if row["full_in_8_bits"]
        for model in row["models"]
    }


@pytest.fixture(autouse = True)
def _all_families(monkeypatch):
    for env in (
        diffusion_memory.WINDOWS_COMMIT_BLOCKS_ENV,
        diffusion_small_host.SMALL_HOST_ENV,
        diffusion_small_host.HOST_RAM_CHECK_ENV,
        diffusion_small_host.DOWNLOAD_FIRST_ENV,
        diffusion_small_host.HOST_RAM_LIMIT_ENV,
        diffusion_fp16_hosted_int8.FP16_CARD_HOSTED_INT8_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(diffusion_families, "family_selectable", lambda _fam: True)
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: True)
    monkeypatch.setattr(diffusion, "sdpa_subquadratic_confirmed", lambda *_a: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "torchao_unavailable_reason", lambda: None)
    monkeypatch.setattr(tq, "is_stubbed", lambda _name: False)
    monkeypatch.setattr(tq, "_smoke_probe", lambda *_a, **_k: True)
    monkeypatch.setattr(
        tq, "_child_probe_table", lambda *_a, **_k: {s: True for s in tq.TQ_SCHEMES}
    )
    monkeypatch.setattr(tq, "_persisted_probe_table", lambda *_a, **_k: None)
    monkeypatch.setattr(
        diffusion_prequant, "restricted_prequant_load_supported", lambda *_a, **_k: True
    )
    monkeypatch.setattr(diffusion_minimax_h3_image, "planned_dit_scheme", lambda *_a: "int8")
    monkeypatch.setattr(video, "_h3_load_schemes", lambda *_a, **_k: ("int8", "int8"))
    media_offers._models.cache_clear()
    yield
    media_offers._models.cache_clear()


@pytest.fixture
def windows_pc(host, monkeypatch):  # noqa: F811
    def make(
        ram_mib,
        *,
        pagefile = 0,
        growth = 0,
        others = 3_000,
        own = 2_500,
        card_mib = 12_282,
        capability = (8, 9),
        dtype = torch.bfloat16,
    ):
        total = ram_mib + pagefile
        avail = max(1_000, ram_mib - others - own)
        host.update(platform = "win32", total = ram_mib, available = avail)
        monkeypatch.setattr(diffusion_memory.sys, "platform", "win32")
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram_mib)
        monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: avail)
        monkeypatch.setattr(diffusion_memory, "_partial_denoiser_pin_supported", lambda *_a: False)
        monkeypatch.setattr(video_minimax_h3, "h3_host_total_bytes", lambda: ram_mib << 20)
        monkeypatch.setattr(
            psutil,
            "virtual_memory",
            lambda: types.SimpleNamespace(total = ram_mib << 20, available = avail << 20),
        )
        state = llama_cpp._WindowsPagefile("custom", growth, False)
        for module, name, answer in (
            (host_memory, "windows_commit_mib", (total - others - own, total)),
            (llama_cpp, "_windows_pagefile_state", state),
            (llama_cpp, "_windows_total_ram_mib", ram_mib),
            (diffusion_fast_load, "_commit_room_mib", total - others - own + growth),
            (diffusion_windows_room, "_own_mib", own),
        ):
            monkeypatch.setattr(module, name, lambda answer = answer: answer)
        monkeypatch.setattr(diffusion_windows_room.time, "sleep", lambda _s: None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: capability)
        memory = diffusion_memory.DeviceMemory(
            "cuda", "cuda", "discrete_vram", max(512, card_mib - 1_024), card_mib
        )
        monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda _t: memory)
        monkeypatch.setattr(diffusion, "snapshot_device_memory", lambda _t: memory)
        return _target("cuda", dtype)

    return make


@pytest.mark.parametrize(
    "repo, card_mib, capability, dtype, ends, refused_order, accepted_order",
    [
        (KLEIN, 8_188, (8, 9), torch.bfloat16, 21_648, [GGUF, FAST, FULL], [FAST, GGUF, FULL]),
        (KLEIN, 12_282, (8, 9), torch.bfloat16, 21_648, [GGUF, FAST, FULL], [FAST, GGUF, FULL]),
        (
            "unsloth/FLUX.2-klein-4B",
            12_282,
            (7, 5),
            torch.float16,
            21_648,
            [GGUF, FAST, FULL],
            [FAST, GGUF, FULL],
        ),
        (KLEIN, 16_384, (8, 9), torch.bfloat16, 18_951, [GGUF, FAST, FULL], [FAST, GGUF, FULL]),
        (KLEIN, 24_564, (8, 9), torch.bfloat16, 18_951, [GGUF, FAST, FULL], [FAST, GGUF, FULL]),
        (KLEIN, 12_282, (7, 0), torch.float16, 24_355, [GGUF, FULL], [FULL, GGUF]),
        (ZIMAGE, 8_188, (8, 9), torch.bfloat16, 18_780, [GGUF, FAST, FULL], [FAST, GGUF, FULL]),
        (
            "unsloth/Z-Image-Turbo",
            12_282,
            (8, 9),
            torch.bfloat16,
            18_780,
            [GGUF, FAST, FULL],
            [FAST, GGUF, FULL],
        ),
    ],
)
def test_windows_commit_limit_puts_gguf_before_an_image_build_that_is_refused(
    windows_pc, monkeypatch, repo, card_mib, capability, dtype, ends, refused_order, accepted_order
):
    for commit_mib, expected, expect_refused in (
        (ends, refused_order, True),
        (ends + 1, accepted_order, False),
    ):
        target = windows_pc(
            16_000,
            pagefile = commit_mib - 16_000,
            card_mib = card_mib,
            capability = capability,
            dtype = dtype,
        )
        assert _offers(target)[repo.lower()] == expected

        fam = diffusion_families.detect_family(repo)
        monkeypatch.setattr(DiffusionBackend, "_target_for_ordinal", lambda *_a, _t = target: _t)
        monkeypatch.setattr(
            diffusion,
            "fp16_card_hosted_int8_plan_source",
            lambda *_a, **_k: "hosted" if capability == (7, 5) else None,
        )
        refusal = DiffusionBackend().precision_refusal_before_unload(
            fam,
            repo,
            kind = "pipeline",
            base_repo = None,
            gguf_filename = None,
            hf_token = None,
        )
        assert (refusal is not None) is expect_refused


@pytest.mark.parametrize(
    "repo, capability, dtype, gguf_ends, former",
    [
        (KLEIN, (8, 9), torch.bfloat16, 18_914, [FAST, GGUF, FULL]),
        (KLEIN, (7, 0), torch.float16, 18_914, [FULL, GGUF]),
        (ZIMAGE, (8, 9), torch.bfloat16, 17_591, [FAST, GGUF, FULL]),
    ],
)
def test_the_order_stays_where_the_load_refuses_the_gguf_too(
    windows_pc, monkeypatch, repo, capability, dtype, gguf_ends, former
):
    gguf_first = [GGUF, *(kind for kind in former if kind != GGUF)]
    for commit_mib, expected in ((gguf_ends, former), (gguf_ends + 1, gguf_first)):
        target = windows_pc(
            16_000, pagefile = commit_mib - 16_000, capability = capability, dtype = dtype
        )
        assert _offers(target)[repo.lower()] == expected
        monkeypatch.setattr(DiffusionBackend, "_target_for_ordinal", lambda *_a, _t = target: _t)
        refusal = DiffusionBackend().precision_refusal_before_unload(
            diffusion_families.detect_family(repo),
            f"unsloth/{repo.split('/')[1]}-GGUF",
            kind = "gguf",
            base_repo = repo,
            gguf_filename = "model-Q4_K_M.gguf",
            hf_token = None,
        )
        assert (refusal is not None) is (expected == former)


def test_windows_image_offer_order_does_not_follow_open_programs_or_a_growing_pagefile(
    windows_pc, monkeypatch
):
    target = windows_pc(16_000, pagefile = 9_000, others = 8_000)
    assert _offers(target)[KLEIN.lower()] == [FAST, GGUF, FULL]

    target = windows_pc(16_000, pagefile = 1_000, growth = 8_000)
    assert _offers(target)[KLEIN.lower()] == [FAST, GGUF, FULL]

    target = windows_pc(16_000, pagefile = 2_432)
    assert _offers(target)[ZIMAGE.lower()] == [GGUF, FAST, FULL]
    monkeypatch.setenv(diffusion_memory.WINDOWS_COMMIT_BLOCKS_ENV, "0")
    assert _offers(target)[ZIMAGE.lower()] == [FAST, GGUF, FULL]


def test_turing_auto_int8_without_a_hosted_convrot_file_is_converted_not_fast_fp8(monkeypatch):
    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: 64 * 1024)
    monkeypatch.setattr(video_minimax_h3, "h3_host_total_bytes", lambda: 64 << 30)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(total = 64 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (7, 5))
    memory = diffusion_memory.DeviceMemory("cuda", "cuda", "discrete_vram", 31 * 1024, 32 * 1024)
    monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda _t: memory)

    target = _target("cuda", torch.float16)
    offers = _offers(target)
    converted = _in_8_bits(target)
    assert offers["black-forest-labs/flux-3-image-klein-base"] == [FULL, GGUF]
    assert "black-forest-labs/flux-3-image-klein-base" in converted
    for hosted_repo in (
        "black-forest-labs/flux-3-image-klein",
        "qwen/qwen-image-2.1",
        "qwen/qwen-image-2.1-turbo",
        "black-forest-labs/flux.2-klein-4b",
        "tongyi-mai/z-image-turbo",
        "openmoss-team/moss-image-sft",
    ):
        assert offers[hosted_repo] == [FAST, GGUF, FULL], hosted_repo
    for free in (512, 60 * 1024):
        monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda f = free: f)
        assert _offers(target)["openmoss-team/moss-image-sft"] == [FAST, GGUF, FULL]


@pytest.mark.parametrize(
    "capability, ram_gib, model, expected_first",
    [
        ((7, 5), 8, "black-forest-labs/flux-3-image-klein-base", GGUF),
        ((7, 5), 16, "black-forest-labs/flux-3-image-klein-base", FULL),
        ((7, 5), 8, "openmoss-team/moss-image-sft", GGUF),
        ((7, 5), 16, "openmoss-team/moss-image-sft", FULL),
        ((7, 5), 12, "black-forest-labs/flux.2-klein-9b", GGUF),
        ((7, 5), 16, "black-forest-labs/flux.2-klein-9b", FULL),
        ((7, 0), 8, "qwen/qwen-image-2.1", GGUF),
        ((7, 0), 16, "qwen/qwen-image-2.1", FULL),
        ((7, 0), 16, "black-forest-labs/flux.1-dev", GGUF),
        ((7, 0), 24, "black-forest-labs/flux.1-dev", FULL),
    ],
)
def test_cards_without_bf16_lead_with_gguf_where_the_image_load_refuses_the_ram(
    monkeypatch, capability, ram_gib, model, expected_first
):
    def unasked(*_a, **_k):
        raise AssertionError("an offer must not ask the Hub")

    monkeypatch.setattr(diffusion_component_sizes, "component_sizes", unasked)
    monkeypatch.setattr(diffusion_te_prequant, "te_prequant_sources_confirmed", unasked)
    monkeypatch.setattr(diffusion_small_host, "spill_capacity_mib", lambda *_a: None)
    monkeypatch.setattr(diffusion, "spill_capacity_mib", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: capability)
    ram_mib = ram_gib * 1024
    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram_mib)
    monkeypatch.setattr(video_minimax_h3, "h3_host_total_bytes", lambda: ram_mib << 20)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: types.SimpleNamespace(total = ram_mib << 20)
    )
    memory = diffusion_memory.DeviceMemory("cuda", "cuda", "discrete_vram", 31 * 1024, 32 * 1024)
    monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda _t: memory)

    target = _target("cuda", torch.float16)
    first = _offers(target)[model]
    assert first[0] == expected_first
    for free in (512, ram_mib - 512):
        monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda f = free: f)
        assert _offers(target)[model] == first

    fam = diffusion_families.detect_family(model)
    parts = diffusion.family_bf16_components_gb(fam, model)
    stored_bytes = int(parts[0] * 1000**3)
    monkeypatch.setattr(
        diffusion_component_sizes,
        "component_sizes",
        lambda *_a, **_k: diffusion_component_sizes.ComponentSizes(
            {
                "transformer": diffusion_component_sizes.ComponentSize(
                    "transformer", stored_bytes, stored_bytes // 2, 0, (("BF16", stored_bytes),)
                )
            }
        ),
    )
    monkeypatch.setattr(
        diffusion,
        "fp16_card_hosted_int8_plan_source",
        lambda f, s, t, *, base = None, **_k: (
            "hosted"
            if diffusion_fp16_hosted_int8._official_hub_base(f, base)
            and diffusion_fp16_hosted_int8.fp16_card_hosted_int8_reason(f, s, t)
            else None
        ),
    )
    fam_target = (
        _target("cuda", torch.float32)
        if diffusion_fp16_guard.fp16_promotes_to_fp32(fam)
        else target
    )
    backend = DiffusionBackend()
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *_a: fam_target)
    monkeypatch.setattr(backend, "_outgoing_host_mib", lambda: 0)
    monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *_a, **_k: None)
    monkeypatch.setattr(
        diffusion_memory,
        "_allocatable_host_memory_mib",
        lambda *_a: host_memory.ram_for_a_load_mib(ram_mib),
    )
    refusal = backend.precision_refusal_before_unload(
        fam,
        model,
        kind = "pipeline",
        base_repo = model,
        gguf_filename = None,
        hf_token = None,
    )
    assert (refusal is not None) is (expected_first == GGUF)


def test_first_offer_goes_through_real_download_plan_route_and_load_pipeline_entry_points(
    windows_pc, monkeypatch, tmp_path
):
    diffusers = pytest.importorskip("diffusers")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import authenticated_via_api_key, get_current_subject
    import routes.inference as inference_routes
    from routes.inference import studio_router

    monkeypatch.setattr(diffusers, "ZImagePipeline", loads._FakePipeline, raising = False)
    monkeypatch.setattr(
        diffusers, "ZImageTransformer2DModel", loads._FakeTransformer, raising = False
    )
    monkeypatch.setattr(
        diffusers,
        "GGUFQuantizationConfig",
        lambda compute_dtype = None: ("quant", compute_dtype),
        raising = False,
    )
    monkeypatch.setattr(diffusion, "clear_gpu_cache", lambda: None)
    loads._FakePipeline.last = {}

    target = windows_pc(16_000, pagefile = 2_432, card_mib = 12_282)
    assert _offers(target)[ZIMAGE.lower()] == [GGUF, FAST, FULL]

    plan_backend, _ = loads._load_backend(monkeypatch)
    monkeypatch.setattr(plan_backend, "_target_for_ordinal", lambda *_a, **_k: target)
    monkeypatch.setattr(
        DiffusionBackend, "_pipeline_planned_denoiser_scheme", lambda *_a, **_k: "int8"
    )
    monkeypatch.setattr(DiffusionBackend, "_dit_prequant_plan_source", lambda *_a, **_k: None)
    monkeypatch.setattr(DiffusionBackend, "_te_prequant_plan_files", lambda *_a, **_k: {})
    monkeypatch.setattr(DiffusionBackend, "_hosted_vae_plan_files", lambda *_a, **_k: {})
    monkeypatch.setattr(
        DiffusionBackend, "_estimate_download_bytes", staticmethod(lambda *_a, **_k: (0, []))
    )
    monkeypatch.setattr(diffusion, "_assert_base_repo_accessible", lambda *_a, **_k: None)
    monkeypatch.setattr(diffusion, "speech_pick_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(diffusion, "get_diffusion_backend", lambda: plan_backend)
    monkeypatch.setattr(inference_routes, "_training_is_active", lambda: False)
    monkeypatch.setattr(inference_routes, "_selected_gpu_ordinal", lambda *_a, **_k: _async_val(0))
    monkeypatch.setattr(inference_routes, "_outgrows_torch_kwarg", lambda *_a, **_k: _async_val({}))

    app = FastAPI()
    app.include_router(studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    demoted_fast = client.post(
        "/api/inference/images/download-plan",
        json = {"model_path": "unsloth/Z-Image-Turbo", "model_kind": "pipeline"},
    )
    assert demoted_fast.status_code == 200
    assert "Z-Image-Turbo in INT8 does not fit into the memory of this computer" in (
        demoted_fast.json()["incompatible_reason"] or ""
    )

    promoted_gguf = client.post(
        "/api/inference/images/download-plan",
        json = {
            "model_path": "unsloth/Z-Image-Turbo-GGUF",
            "gguf_filename": "z-image-turbo-Q4_K_M.gguf",
            "base_repo": "unsloth/Z-Image-Turbo",
            "model_kind": "gguf",
            "engine": "diffusers",
        },
    )
    assert promoted_gguf.status_code == 200
    assert promoted_gguf.json()["incompatible_reason"] is None

    load_backend, _ = loads._load_backend(monkeypatch)
    monkeypatch.setattr(load_backend, "_target_for_ordinal", lambda *_a, **_k: target)
    monkeypatch.setattr(diffusion, "torchao_offload_plan", lambda plan, _scheme, **_k: plan)

    with pytest.raises(RuntimeError, match = "Z-Image-Turbo in INT8 does not fit"):
        loads._load(load_backend, _pipeline_prequant_planned = "int8")

    class _GgufTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias = False)

        @classmethod
        def from_single_file(cls, *_a, **_k):
            return cls()

    class _GgufPipe:
        def __init__(self, transformer = None) -> None:
            self.transformer = transformer if transformer is not None else _GgufTransformer()

        def to(self, *_a, **_k):
            return self

    class _GgufPipeline:
        @classmethod
        def from_pretrained(cls, _base, **kwargs):
            return _GgufPipe(kwargs.get("transformer"))

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(diffusers, "ZImagePipeline", _GgufPipeline, raising = False)
    monkeypatch.setattr(diffusers, "ZImageTransformer2DModel", _GgufTransformer, raising = False)
    monkeypatch.setattr(
        diffusion, "denoiser_modules", lambda pipe: [("transformer", pipe.transformer)]
    )
    gguf_file = tmp_path / "z-image-turbo-Q4_K_M.gguf"
    gguf_file.write_bytes(b"GGUF" + bytes([3, 0, 0, 0]) + bytes(64))
    for helper in (
        "install_lowbit_iq",
        "install_exact_dequant",
        "install_gguf_mmap",
        "refuse_cast_without_ram",
        "_install_gguf_dim_restore",
        "_register_unregistered_single_file_classes",
        "_install_saved_names",
        "_dequantize_gguf_outside_linears",
    ):
        if hasattr(diffusion, helper):
            monkeypatch.setattr(diffusion, helper, lambda *_a, **_k: None)

    status = load_backend.load_pipeline(
        str(tmp_path),
        gguf_filename = gguf_file.name,
        base_repo = ZIMAGE,
        display_repo_id = "unsloth/Z-Image-Turbo-GGUF",
        model_kind = "gguf",
    )
    assert status["loaded"] is True and status["model_kind"] == "gguf"


async def _async_val(val):
    return val
