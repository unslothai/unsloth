# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
import sys
from pathlib import Path

import pytest

import main
from core.inference import diffusion_engine_router as router
from core.inference import ensure_model, media_catalog, torch_free
from core.inference.diffusion_families import detect_family
from core.inference.load_policy import LoadPolicy
from core.inference.video_families import detect_video_family
from core.inference.video_sd_cpp import refuse_without_torch
from studio_mcp import loading, model_downloads
from studio_mcp.outputs import DownloadRef, LoadResult
from utils.account_context import OWNER

from . import test_studio_tools_chat as chat_tools
from .test_studio_tools_chat import (  # noqa: F401  (fixtures)
    isolated_auth,
    server_loop,
    studio_home,
)

PAGE = (
    Path(__file__).resolve().parents[2]
    / "frontend/src/features/model-picker/components/model-selector/model-catalog.ts"
)


@pytest.fixture
def no_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: None)


def _rows(device = "cpu"):
    return media_catalog.media_catalog_payload(device = device).models


@pytest.mark.parametrize("device", ["cpu", None])
def test_every_listed_model_can_load(no_torch, device):
    rows = _rows(device)
    images = [row for row in rows if row.kind == "image"]
    videos = [row for row in rows if row.kind == "video"]
    assert {"unsloth/Z-Image-Turbo-GGUF", "unsloth/FLUX.2-klein-4B-GGUF"} <= {r.id for r in images}
    assert {"unsloth/Wan2.2-TI2V-5B-GGUF", "unsloth/MiniMax-H3-GGUF"} <= {r.id for r in videos}
    for row in images:
        fam = detect_family(row.id)
        assert fam.name == row.family
        router.refuse_diffusers_without_torch(fam, "gguf", router.ENGINE_SD_CPP)
    for row in videos:
        fam = detect_video_family(row.id)
        assert fam.name == row.family
        refuse_without_torch(fam, "gguf", row.id)
    assert all(row.low_vram and row.size_bytes is None for row in rows)


def test_the_images_page_and_the_catalog_list_the_same_files(no_torch):
    page = PAGE.read_text(encoding = "utf-8")
    page = page[: page.index('scope: "video"')]
    ggufs = re.findall(r'gguf\("([^"]+)"', page)
    layered = ["unsloth/Qwen-Image-Layered-GGUF"]
    assert [row.id for row in _rows() if row.kind == "image"] == ggufs + layered


def test_a_missing_diffusers_hides_no_native_model(no_torch, monkeypatch):
    listed = _rows()
    monkeypatch.setitem(sys.modules, "diffusers", None)
    assert _rows() == listed
    assert {row.kind for row in listed} == {"image", "video"}


def test_with_torch_the_pipelines_are_listed_as_before(monkeypatch):
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: object())
    monkeypatch.setattr(media_catalog, "family_selectable", lambda _fam: True)
    ids = {row.id for row in _rows("cuda")}
    assert "unsloth/Z-Image-Turbo" in ids and "unsloth/Z-Image-Turbo-GGUF" not in ids


@pytest.mark.usefixtures("isolated_auth", "studio_home", "server_loop")
def test_a_chat_lists_and_loads_a_picture_model(no_torch, monkeypatch):
    loaded = []

    async def load(*_a, kind, model, **_k):
        loaded.append(model)
        return LoadResult(kind = kind, model = model, loaded = True)

    async def download(*_a, model, kind, **_k):
        return DownloadRef(kind = kind, model = model, status = "completed")

    monkeypatch.setattr(loading, "load_media", load)
    monkeypatch.setattr(model_downloads, "start", download)
    monkeypatch.setattr(ensure_model, "current_load_policy", lambda: LoadPolicy.BESIDE_ONLY)
    monkeypatch.setattr(ensure_model, "media_load_keeps_chat", lambda _owner: True)
    catalog = {"models": [row.model_dump() for row in _rows()]}
    chat_tools.studio(
        monkeypatch,
        {**chat_tools.CATALOG, ("GET", "/api/inference/media/catalog"): catalog},
    )
    said = chat_tools.bridge(OWNER, "list_models", {"source": "catalog", "kind": "image"})
    assert "unsloth/Z-Image-Turbo-GGUF" in said and '"unsloth/Z-Image-Turbo"' not in said
    said = chat_tools.bridge(OWNER, "load_model", {"model": "unsloth/Z-Image-Turbo-GGUF"})
    assert loaded == ["unsloth/Z-Image-Turbo-GGUF"], said


@pytest.mark.parametrize("absent", [True, False])
def test_the_page_learns_that_pictures_run_through_vulkan(monkeypatch, absent):
    monkeypatch.setattr(torch_free, "torch_absent", lambda: absent)
    monkeypatch.setattr(main, "_image_gguf_vulkan", None)
    monkeypatch.setattr(main, "_image_gguf_vulkan_probed_at", None)
    monkeypatch.setattr(main, "_probe_image_gguf_vulkan", lambda: True)
    monkeypatch.setattr(main, "_dense_quant_supported", lambda: False)
    assert main.get_system_info(current_subject = "test")["image_gguf_vulkan"] is absent
