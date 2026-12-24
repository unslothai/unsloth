# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from core.inference import diffusion, diffusion_engine_router as router, torch_free
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS, ENGINE_MLX, ENGINE_SD_CPP
from core.inference.torch_free import TorchRequiredError
from models.inference import DiffusionLoadRequest
from routes import inference as images_route

PICK_GGUF, NO_GGUF = torch_free.TORCH_REQUIRED_MSG, torch_free.TORCH_REQUIRED_NO_GGUF_MSG


@pytest.fixture
def no_torch(monkeypatch):
    monkeypatch.setattr(torch_free, "torch_absent", lambda: True)


@pytest.fixture
def no_network(monkeypatch):
    from core.inference import diffusion_hub_evidence

    monkeypatch.setattr(diffusion_hub_evidence, "prefetch_for_pick", lambda *_a, **_k: None)

    def planned(*_a, **_k):
        raise AssertionError("a pick that cannot run was planned")

    monkeypatch.setattr(diffusion.DiffusionBackend, "download_plan", planned)


@pytest.mark.parametrize(
    "repo, message",
    [
        ("stabilityai/sdxl-turbo", NO_GGUF),
        ("unsloth/Z-Image-Turbo", PICK_GGUF),
    ],
)
def test_the_plan_reports_a_pick_that_needs_torch(no_torch, no_network, repo, message):
    answer = asyncio.run(
        images_route.diffusion_download_plan(DiffusionLoadRequest(model_path = repo), "t")
    )
    assert answer.incompatible_reason == message
    assert answer.entries == [] and answer.plan_failed is False


def test_the_loads_refuse_the_same_way(no_torch, no_network, monkeypatch):
    monkeypatch.setattr(images_route, "_guard_diffusion_load_against_training", lambda: None)
    call = images_route.load_diffusion_model_gated(
        DiffusionLoadRequest(model_path = "stabilityai/sdxl-turbo"), "t", user_initiated = True
    )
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


def test_a_torch_that_is_installed_but_broken_counts_as_installed(monkeypatch):
    monkeypatch.setitem(torch_free.sys.modules, "torch", None)
    monkeypatch.setattr(torch_free, "_torch_spec", object)
    assert torch_free.torch_absent() is False
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: None)
    assert torch_free.torch_absent() is True
