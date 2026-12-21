# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The chat picker's on-device models, and the names a chat swap finds them by after an unload."""

from __future__ import annotations

import asyncio
import json
import struct
from types import SimpleNamespace

import pytest

import core.inference.chat_image_models as chat_models
import core.inference.chat_media_swap as swap
import core.inference.media_model_index as index
import routes.models as models_route
from core.inference.media_model_index import IMAGE_TASK


def _write(path):
    path.parent.mkdir(parents = True, exist_ok = True)
    if path.suffix == ".gguf":
        key, arch = b"general.architecture", b"qwen_image" if "Qwen" in path.name else b"flux"
        head = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key
        path.write_bytes(head + struct.pack("<IQ", 8, len(arch)) + arch + b"\0" * 64)
    elif path.suffix == ".safetensors":
        header = json.dumps({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    else:
        path.write_text(json.dumps({"_class_name": "StableDiffusionXLPipeline"}))


@pytest.fixture
def library(tmp_path, monkeypatch):
    """``library(path, *files)`` puts files on disk as one scanned model row."""
    rows = []
    monkeypatch.setattr(models_route, "collect_local_models", lambda root, **_: list(rows))
    monkeypatch.setattr(models_route, "_local_model_task", lambda info: IMAGE_TASK)
    index.invalidate_index()

    def add(
        path,
        *files,
        repo_id = None,
    ):
        target = tmp_path / path
        for name in files:
            _write(target / name)
        if not files:
            _write(target)
        rows.append(
            SimpleNamespace(
                id = repo_id or str(target),
                model_id = repo_id,
                display_name = target.stem,
                path = str(target),
                source = "hf_cache" if repo_id else "custom",
                active_cache = True if repo_id else None,
                model_format = None,
                partial = False,
            )
        )
        index.invalidate_index()
        return target

    yield add
    index.invalidate_index()


def _files():
    return sorted(
        (m.pick.model_path, m.pick.gguf_filename or "") for m in chat_models.chat_image_models()
    )


def test_every_listed_model_resolves_to_itself(tmp_path, library):
    library("a/sdxl-merge.safetensors")
    library("b/sdxl-merge.safetensors")
    library("b/sdxl-Merge.safetensors")
    library("quants", "flux1-merge-Q4_K_M.gguf", "flux1-merge-Q8_0.gguf")
    library("lone", "sdxl-only.safetensors")
    library("pipe", "model_index.json")
    models = chat_models.chat_image_models()
    assert len(models) == 7
    for model in models:
        name = chat_models.generator_name(model.pick.model_path, model.pick.gguf_filename)
        assert chat_models.resolve_chat_image_model(name) == model.pick


def test_models_that_only_edit_are_left_out_file_by_file(tmp_path, library):
    library("QwenImageEdit-2511.safetensors")
    library("bundle", "QwenImageEdit-2511.safetensors")
    mixed = library("mixed", "flux1-merge-Q4_K_M.gguf", "QwenImageEdit-2511-Q8_0.gguf")
    assert _files() == [(str(mixed), "flux1-merge-Q4_K_M.gguf")]


def test_a_base_repo_cached_for_its_configs_is_not_listed(library):
    manifest = json.dumps({"_class_name": "StableDiffusionXLPipeline", "unet": ["diffusers", "x"]})
    base = library("base", "model_index.json", repo_id = "org/sdxl-base")
    (base / "model_index.json").write_text(manifest)
    (base / "unet").mkdir()
    (base / "unet/config.json").write_text("{}")
    index.invalidate_index()
    assert _files() == []
    _write(base / "unet/diffusion_pytorch_model.safetensors")
    index.invalidate_index()
    assert _files() == [(str(base), "")]


def test_a_name_that_is_not_listed_resolves_to_nothing(tmp_path, library, monkeypatch):
    folder = library("models/sdxl-merge.safetensors").parent
    _write(tmp_path / "org/repo/sdxl-only.safetensors")
    monkeypatch.chdir(tmp_path)
    for name in (
        str(folder),
        f"{folder}:gone.safetensors",
        f"{folder}:../org/repo/sdxl-only.safetensors",
        "org/repo",
        "org/repo:sdxl-only.safetensors",
    ):
        assert chat_models.resolve_chat_image_model(name) is None


def test_a_name_shared_by_two_folders_is_not_guessed(library):
    first = library("a/sdxl-merge.safetensors")
    name = "sdxl-merge:sdxl-merge.safetensors"
    assert chat_models.resolve_chat_image_model(name).model_path == str(first.parent)
    library("b/sdxl-merge.safetensors")
    assert chat_models.resolve_chat_image_model(name) is None


@pytest.mark.parametrize("quant", ["Q4_K_M", "Q8_0"])
def test_the_quant_that_was_loaded_is_the_one_that_comes_back(library, quant):
    files = ("flux1-merge-Q4_K_M.gguf", "flux1-merge-Q8_0.gguf")
    library("snap", *files, repo_id = "org/flux1-merge-GGUF")
    name = chat_models.generator_name("org/flux1-merge-GGUF", f"flux1-merge-{quant}.gguf")
    image = swap.StudioImage("unsloth", render = None)
    asyncio.run(image.prepare(name))
    assert image._prepared[1].gguf_filename == f"flux1-merge-{quant}.gguf"


def test_the_swap_prepares_a_loose_checkpoint_by_the_name_chat_sends(library):
    folder = library("comfy/sdxl-merge.safetensors").parent
    image = swap.StudioImage("unsloth", render = None)
    asyncio.run(image.prepare(f"{folder}:sdxl-merge.safetensors"))
    assert image._prepared[1].gguf_filename == "sdxl-merge.safetensors"
    with pytest.raises(swap.SwapUnavailable, match = "no downloaded image model matches"):
        asyncio.run(image.prepare(f"{folder}:gone.safetensors"))


@pytest.mark.parametrize("via_api_key, managed", [(False, False), (True, False), (False, True)])
def test_only_a_caller_that_may_name_a_generator_gets_the_list(
    library, monkeypatch, via_api_key, managed
):
    from routes import inference

    folder = library("comfy/sdxl-merge.safetensors").parent
    monkeypatch.setattr(
        inference.account_access, "account_scope", lambda: "acct" if managed else None
    )
    status = {"loaded": True, "repo_id": str(folder), "gguf_filename": "sdxl-merge.safetensors"}
    monkeypatch.setattr(inference, "_resident_media_status", lambda task: status)
    rows = asyncio.run(inference.chat_image_model_list("u", via_api_key)).models
    if via_api_key or managed:
        assert rows == []
        return
    assert [(r.name, r.model_path, r.model_kind, r.loaded) for r in rows] == [
        ("sdxl-merge", str(folder), "single_file", True)
    ]


@pytest.mark.parametrize(
    "explicit, via_api_key, managed, can_swap, expected",
    [
        (True, False, False, True, "/comfy:a.safetensors"),
        (False, False, False, True, None),
        (True, True, False, True, None),
        (True, False, True, True, None),
        (True, False, False, False, None),
    ],
)
def test_status_names_the_swap_model_only_where_chat_can_use_it(
    monkeypatch, explicit, via_api_key, managed, can_swap, expected
):
    from core.inference import diffusion_engine_router
    from routes import inference

    monkeypatch.setattr(inference, "_loads_anything", lambda: True)
    monkeypatch.setattr(inference.account_access, "resident_hidden", lambda *a: False)
    monkeypatch.setattr(
        inference.account_access, "account_scope", lambda: "acct" if managed else None
    )
    engine = SimpleNamespace(status = lambda: {"loaded": False})
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(swap, "chat_can_swap", lambda **_: can_swap)
    monkeypatch.setattr(swap, "default_image_model", lambda: "/comfy:a.safetensors")
    status = asyncio.run(inference.diffusion_status("u", via_api_key, explicit))
    # An API-key caller gets the redacted dict.
    status = status if isinstance(status, dict) else status.model_dump()
    assert status["chat_swap_available"] is can_swap
    assert status["chat_swap_model"] == expected
