# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import diffusion, diffusion_engine_router as router, torch_free, video as v
from core.inference import video_sd_cpp as native
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS, ENGINE_MLX, ENGINE_SD_CPP
from core.inference.torch_free import TorchRequiredError
from models.inference import DiffusionLoadRequest, VideoLoadRequest
from routes import inference as images_route, video as video_route

COMMON = "needs PyTorch, which this install does not have"
PICK_GGUF, NO_GGUF = torch_free.TORCH_REQUIRED_MSG, torch_free.TORCH_REQUIRED_NO_GGUF_MSG
IMAGE_PLAN, VIDEO_PLAN = images_route.diffusion_download_plan, video_route.video_download_plan


def _is_the_common_refusal(text):
    """The pages find the refusal by these words and answer it with the upgrade."""
    return COMMON in text and "upgrade to the full install" in text.lower()


@pytest.fixture
def no_torch(monkeypatch):
    for module in (torch_free, v, native):
        monkeypatch.setattr(module, "torch_absent", lambda: True)


@pytest.fixture
def no_network(monkeypatch):
    from core.inference import diffusion_hub_evidence

    monkeypatch.setattr(diffusion_hub_evidence, "prefetch_for_pick", lambda *_a, **_k: None)

    def planned(*_a, **_k):
        raise AssertionError("a pick that cannot run was planned")

    monkeypatch.setattr(diffusion.DiffusionBackend, "download_plan", planned)


@pytest.mark.parametrize(
    "plan, request_type, repo, message",
    [
        (IMAGE_PLAN, DiffusionLoadRequest, "unsloth/Z-Image-Turbo", PICK_GGUF),
        (VIDEO_PLAN, VideoLoadRequest, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", PICK_GGUF),
        (VIDEO_PLAN, VideoLoadRequest, "nvidia/Cosmos3-Edge", NO_GGUF),
    ],
)
def test_the_plan_reports_a_pick_that_needs_torch(
    no_torch, no_network, plan, request_type, repo, message
):
    answer = asyncio.run(plan(request_type(model_path = repo), "t"))
    assert answer.incompatible_reason == message
    assert answer.incompatible_code == "needs_pytorch"
    assert answer.entries == [] and answer.plan_failed is False


def test_the_loads_refuse_the_same_way(no_torch, no_network, monkeypatch):
    monkeypatch.setattr(images_route, "_guard_diffusion_load_against_training", lambda: None)
    monkeypatch.setattr(video_route, "_guard_video_load_against_training", lambda: None)
    for call in (
        images_route.load_diffusion_model_gated(
            DiffusionLoadRequest(model_path = "stabilityai/sdxl-turbo"), "t", user_initiated = True
        ),
        video_route.load_video_model_gated(
            VideoLoadRequest(model_path = "nvidia/Cosmos3-Edge"), "t", user_initiated = True
        ),
    ):
        with pytest.raises(HTTPException) as refused:
            asyncio.run(call)
        assert refused.value.status_code == 400
        assert refused.value.detail == NO_GGUF


def test_only_a_native_gguf_passes_without_torch(no_torch):
    fam = detect_family("z-image")
    for engine in (None, ENGINE_SD_CPP, ENGINE_MLX):
        router.refuse_diffusers_without_torch(fam, "gguf", engine)
    for kind, engine in (("gguf", ENGINE_DIFFUSERS), ("pipeline", None), ("single_file", None)):
        with pytest.raises(TorchRequiredError):
            router.refuse_diffusers_without_torch(fam, kind, engine)
    with pytest.raises(TorchRequiredError):
        router.refuse_diffusers_without_torch(None, "gguf")


@pytest.mark.parametrize("absent", [True, False])
def test_restyle_setup_says_so_before_its_download(monkeypatch, absent):
    from core.inference import video_restyle_setup as setup

    monkeypatch.setattr(setup, "torch_absent", lambda: absent)
    refusal = setup.hardware_plan(platform = "darwin", working_set = 60 << 30)["refusal"]
    assert _is_the_common_refusal(refusal) if absent else refusal is None


@pytest.mark.parametrize(
    "devices, said", [([], "NVIDIA GPU"), ([("", False, 24 << 30, "card")], "at least 31 GB")]
)
def test_restyle_does_not_ask_for_pytorch_where_the_gpu_could_not_run_it(
    monkeypatch, devices, said
):
    from core.inference import video_restyle_setup as setup

    monkeypatch.setattr(setup, "torch_absent", lambda: True)
    refusal = setup.hardware_plan(platform = "linux", devices = devices)["refusal"]
    assert said in refusal and "PyTorch" not in refusal


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("gib, refused", [(48, None), (24, "at least 31 GB")])
def test_the_page_learns_whether_pytorch_is_all_restyle_lacks(monkeypatch, native, gib, refused):
    from utils.hardware import hardware as hw, nvidia

    monkeypatch.setattr(torch_free, "torch_absent", lambda: True)
    # Restyle installs its own engine, so a missing llama.cpp says nothing about it.
    monkeypatch.setattr(hw, "_native_video_available", lambda: native)
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(torch_free.sys, "platform", "linux")
    monkeypatch.setattr(nvidia, "get_cuda_device_info", lambda: [("", False, gib << 30, "card")])
    said = hw.restyle_capability()
    assert said["video_restyle_needs_pytorch"] is (refused is None)
    assert (
        said["video_restyle_refusal"] is None
        if refused is None
        else refused in said["video_restyle_refusal"]
    )
    monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
    assert hw.restyle_capability() == {
        "video_restyle_needs_pytorch": False,
        "video_restyle_refusal": None,
    }


@pytest.mark.parametrize("ram_gib, refused", [(96, None), (36, "can use 24.0 GB")])
def test_an_unreadable_metal_memory_is_estimated_from_ram_like_the_setup(
    monkeypatch, ram_gib, refused
):
    from core.inference import mlx_diffusion_backend, video_restyle_setup as setup
    import utils.hardware as hardware
    from utils.hardware import hardware as hw

    monkeypatch.setattr(torch_free, "torch_absent", lambda: True)
    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(torch_free.sys, "platform", "darwin")
    monkeypatch.setattr(hw, "_metal_recommended_working_set_bytes", lambda *, allow_import = True: 0)
    monkeypatch.setattr(mlx_diffusion_backend, "_total_ram_bytes", lambda: ram_gib << 30)
    said = hw.restyle_capability()
    assert said["video_restyle_needs_pytorch"] is (refused is None)
    assert said["video_restyle_refusal"] == setup.gpu_plan()["refusal"]
    assert (
        said["video_restyle_refusal"] is None
        if refused is None
        else refused in said["video_restyle_refusal"]
    )


def test_the_restyle_answer_never_imports_mlx(monkeypatch):
    import utils.hardware as hardware
    from utils.hardware import hardware as hw

    asked = []
    monkeypatch.setattr(torch_free, "torch_absent", lambda: True)
    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(torch_free.sys, "platform", "darwin")
    monkeypatch.setattr(
        hw,
        "_metal_recommended_working_set_bytes",
        lambda *, allow_import = True: asked.append(allow_import) or 60 << 30,
    )
    assert hw.restyle_capability() == {
        "video_restyle_needs_pytorch": True,
        "video_restyle_refusal": None,
    }
    assert asked == [False]


@pytest.mark.parametrize("absent", [True, False])
def test_the_restyle_status_imports_mlx_only_with_pytorch(monkeypatch, absent):
    from core.inference import video_restyle_setup as setup

    asked = []
    monkeypatch.setattr(setup, "torch_absent", lambda: absent)
    monkeypatch.setattr(
        setup,
        "metal_working_set",
        lambda *, allow_import = True: asked.append(allow_import) or 60 << 30,
    )
    refusal = setup.hardware_plan(platform = "darwin")["refusal"]
    assert _is_the_common_refusal(refusal) if absent else refusal is None
    assert asked == [not absent]


def test_a_torch_that_is_installed_but_broken_counts_as_installed(monkeypatch):
    monkeypatch.setitem(torch_free.sys.modules, "torch", None)
    monkeypatch.setattr(torch_free, "_torch_spec", object)
    assert torch_free.torch_absent() is False
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: None)
    assert torch_free.torch_absent() is True


class _PastTheCheck(Exception):
    """The route went on to its next step."""


@pytest.fixture
def chat_model(monkeypatch, tmp_path):
    def past(*_a, **_k):
        raise _PastTheCheck

    # The step right after the check: nothing is unloaded or downloaded before it.
    monkeypatch.setattr(images_route, "_refuse_missing_adapter_base", past)
    monkeypatch.setattr(images_route, "_managed_engine_offer_for", lambda *_a: None)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    )
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 64)
    return tmp_path


def _chat_load(path, step, **fields):
    app = SimpleNamespace(state = SimpleNamespace(llama_parallel_slots = 1))
    request = SimpleNamespace(app = app, headers = {}, state = SimpleNamespace())
    if step == "load":
        body = images_route.LoadRequest(model_path = str(path), **fields)
        run = images_route._load_model_impl(body, request, current_subject = "t")
    else:
        body = images_route.ValidateModelRequest(model_path = str(path), **fields)
        run = images_route.validate_model.__wrapped__(body, request, current_subject = "t")
    asyncio.run(run)


@pytest.mark.parametrize("step", ["validate", "load"])
def test_a_safetensors_chat_model_is_refused_before_anything_else(
    no_torch, chat_model, step, monkeypatch
):
    from utils.hardware import hardware

    # MLX on a Mac loads it without PyTorch.
    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: False)
    with pytest.raises(HTTPException) as refused:
        _chat_load(chat_model, step)
    assert refused.value.status_code == 400
    assert refused.value.detail == PICK_GGUF and _is_the_common_refusal(PICK_GGUF)


@pytest.mark.parametrize("step", ["validate", "load"])
def test_a_safetensors_chat_model_loads_where_torch_is(chat_model, step, monkeypatch):
    monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
    with pytest.raises((_PastTheCheck, HTTPException)) as went_on:
        _chat_load(chat_model, step)
    assert COMMON not in str(getattr(went_on.value, "detail", ""))


def test_a_model_vllm_can_take_keeps_that_offer(no_torch, chat_model, monkeypatch):
    monkeypatch.setattr(
        images_route, "_managed_engine_offer_for", lambda *_a: {"engines": ["vllm"]}
    )
    with pytest.raises((_PastTheCheck, HTTPException)) as went_on:
        _chat_load(chat_model, "validate")
    assert COMMON not in str(getattr(went_on.value, "detail", ""))


@pytest.mark.parametrize(
    "engine, fields, mac, refused",
    [
        ("auto", {}, None, True),
        ("auto", {"is_lora": True}, None, True),
        ("vllm", {}, None, False),
        ("auto", {"is_gguf": True}, None, False),
        ("auto", {"audio_cpp": object()}, None, False),
        ("auto", {"identifier": "bosonai/higgs-tts-2-3b-base"}, None, True),
        ("auto", {}, "mlx", False),
        ("auto", {}, "cpu", True),
        ("auto", {"identifier": "bosonai/higgs-tts-2-3b-base"}, "mlx", True),
    ],
)
def test_only_what_unsloth_itself_would_load_needs_torch(
    no_torch, monkeypatch, engine, fields, mac, refused
):
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: mac is not None)
    monkeypatch.setattr(
        hardware, "ensure_hardware_detected", lambda: hardware.DeviceType(mac or "cpu")
    )
    config = SimpleNamespace(**{"identifier": "unsloth/Qwen3-0.6B", "is_gguf": False, **fields})
    assert images_route._needs_absent_torch(config, engine) is refused


def test_the_api_names_pytorch_for_a_downloaded_checkpoint(no_torch, chat_model, monkeypatch):
    from core.inference import local_model_resolver as resolver

    monkeypatch.setattr(resolver, "_host_has_a_non_gguf_backend", lambda: False)
    embedding = chat_model / "embedding"
    embedding.mkdir()
    (embedding / "config.json").write_text(
        json.dumps({"model_type": "bert", "architectures": ["BertModel"]})
    )
    (embedding / "model.safetensors").write_bytes(b"\0" * 64)
    rows = [
        SimpleNamespace(id = name, model_id = name, path = str(path), partial = False)
        for name, path in (("org/chat", chat_model), ("org/embedding", embedding))
    ]

    async def catalog():
        return rows

    async def objects():
        return []

    monkeypatch.setattr(images_route, "_cached_local_catalog", catalog)
    monkeypatch.setattr(images_route, "_openai_catalog_objects", objects)
    assert _is_the_common_refusal(asyncio.run(images_route._unavailable_model_message("org/chat")))
    assert "not a chat model" in asyncio.run(
        images_route._unavailable_model_message("org/embedding")
    )


@pytest.mark.parametrize("absent", [True, False])
def test_the_native_engine_names_pytorch_instead_of_a_gpu(monkeypatch, absent):
    from core.inference import sd_cpp_backend
    from core.inference.diffusion_lora import lora_unavailable_reason

    monkeypatch.setattr(torch_free, "torch_absent", lambda: absent)
    way_out = sd_cpp_backend._diffusers_way_out("batched generation")
    lora = lora_unavailable_reason(
        engine = "sd_cpp", family = "minimax-h3-image", model_kind = "gguf", transformer_quant = None
    )
    # images/lib/lora-reload.ts finds the refusal by this sentence.
    assert "sd.cpp engine cannot apply LoRAs to" in lora
    if absent:
        assert _is_the_common_refusal(way_out) and _is_the_common_refusal(lora)
    else:
        assert way_out == "run on a GPU (diffusers) for batched generation"
        assert COMMON not in lora


def test_mask_from_text_names_pytorch(monkeypatch):
    from core.inference import diffusion_segment as segment

    monkeypatch.setattr(segment, "transformers_supports_sam3", lambda: False)
    monkeypatch.setattr(segment, "torch_absent", lambda: True)
    assert segment.status()["reason"] == (
        "Mask from text needs PyTorch, which this install does not have. Upgrade to the full install to add it."
    )
    monkeypatch.setattr(segment, "torch_absent", lambda: False)
    assert "transformers 5" in segment.status()["reason"]
