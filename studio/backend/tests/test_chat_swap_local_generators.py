# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat names a local image model by its folder and file; the swap has to find it again once it is unloaded."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.inference.chat_media_swap as swap
import core.inference.media_auto_switch as mas
import core.inference.media_model_index as index
from core.inference.media_model_index import IMAGE_TASK, MediaModelPick


@pytest.fixture
def scanned(monkeypatch):
    rows: dict[str, MediaModelPick] = {}
    monkeypatch.setattr(index, "_cached_index", lambda task: rows)
    return rows


def _resolve(name):
    return index.resolve_local_media_path(str(name), task = IMAGE_TASK)


def test_each_checkpoint_in_a_shared_folder_resolves_to_itself(tmp_path, scanned):
    for name in ("a.safetensors", "b.safetensors", "c-Q8_0.gguf"):
        (tmp_path / name).write_bytes(b"x")
    folder = str(tmp_path)
    assert _resolve(f"{folder}:a.safetensors") == MediaModelPick(
        folder, folder, "a.safetensors", "single_file"
    )
    assert _resolve(f"{folder}:b.safetensors").gguf_filename == "b.safetensors"
    assert _resolve(f"{folder}:c-Q8_0.gguf").model_kind == "gguf"
    # The folder alone does not say which.
    assert _resolve(folder) is None


def test_folders_that_load_whole_resolve_by_path(tmp_path, scanned):
    pipeline, lone = tmp_path / "pipe", tmp_path / "lone"
    pipeline.mkdir()
    lone.mkdir()
    (pipeline / "model_index.json").write_text("{}")
    (lone / "only.safetensors").write_bytes(b"x")
    assert _resolve(pipeline) == MediaModelPick(str(pipeline), str(pipeline))
    assert _resolve(lone) == MediaModelPick(str(lone), str(lone))


def test_a_colon_in_the_folder_name_is_not_the_separator(tmp_path, scanned):
    folder = tmp_path / "sd:xl"
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this filesystem refuses ':'")
    (folder / "a.safetensors").write_bytes(b"x")
    assert _resolve(f"{folder}:a.safetensors").model_path == str(folder)


@pytest.mark.parametrize(
    "file", ["missing.safetensors", "../outside.safetensors", "notes.txt", "", "a.safetensors.bak"]
)
def test_nothing_outside_the_folder_or_unloadable_resolves(tmp_path, scanned, file):
    folder = tmp_path / "models"
    folder.mkdir()
    (tmp_path / "outside.safetensors").write_bytes(b"x")
    for name in ("a.safetensors", "b.safetensors", "notes.txt", "a.safetensors.bak"):
        (folder / name).write_bytes(b"x")
    assert _resolve(f"{folder}:{file}") is None


def test_a_repo_id_is_never_read_as_a_path(scanned):
    assert _resolve("org/repo") is None
    assert _resolve("org/repo:Q4_K_M.gguf") is None


@pytest.mark.skipif(index.os.name == "nt", reason = "a // path is a network share there")
def test_a_scanned_network_folder_resolves_without_a_disk_probe(monkeypatch, scanned):
    share = "//nas/comfy"
    scanned["a"] = MediaModelPick("a", share, "a.safetensors", "single_file")

    def probe(*_):
        raise AssertionError("probed a network path")

    monkeypatch.setattr(index, "_loadable_directory", probe)
    monkeypatch.setattr(index, "_loader_can_open", probe)
    monkeypatch.setattr(index.os.path, "isdir", probe)
    assert _resolve(f"{share}:a.safetensors") == MediaModelPick(
        share, share, "a.safetensors", "single_file"
    )
    assert _resolve(f"{share}:other.safetensors") is None


def test_the_swap_prepares_a_local_checkpoint_by_the_name_chat_sends(
    tmp_path, monkeypatch, scanned
):
    from core.inference import media_locality

    (tmp_path / "a.safetensors").write_bytes(b"x")
    monkeypatch.setattr(mas, "_resolve_pick", lambda *a: None)
    monkeypatch.setattr(swap, "_last_image_model", {})
    monkeypatch.setattr(media_locality, "is_edit_only", lambda pick: False)
    image = swap.StudioImage("unsloth", render = None)
    asyncio.run(image.prepare(f"{tmp_path}:a.safetensors"))
    assert image._prepared[1].gguf_filename == "a.safetensors"
    with pytest.raises(swap.SwapUnavailable, match = "no downloaded image model matches"):
        asyncio.run(image.prepare(f"{tmp_path}:gone.safetensors"))


def test_generator_name_keeps_the_file_only_for_a_folder():
    assert index.generator_name("/comfy", "a.safetensors") == "/comfy:a.safetensors"
    assert index.generator_name("D:\\comfy", "a.gguf") == "D:\\comfy:a.gguf"
    assert index.generator_name("org/repo", "a.gguf") == "org/repo"
    assert index.generator_name("/comfy/pipe", None) == "/comfy/pipe"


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
