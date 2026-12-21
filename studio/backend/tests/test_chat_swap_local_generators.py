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


def test_a_repo_id_is_never_read_as_a_path(tmp_path, monkeypatch, scanned):
    for folder, name in (("org/repo", "only.safetensors"), ("org/pipe", "model_index.json")):
        (tmp_path / folder).mkdir(parents = True)
        (tmp_path / folder / name).write_text("{}")
    monkeypatch.chdir(tmp_path)
    for name in ("org/repo", "org/pipe", "org/repo:only.safetensors"):
        assert _resolve(name) is None
    # The CLI passes a path as typed.
    assert _resolve("./org/pipe").model_path == "./org/pipe"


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


def test_generator_name_keeps_the_file_where_the_index_can_find_it():
    assert index.generator_name("/comfy", "a.safetensors") == "/comfy:a.safetensors"
    assert index.generator_name("D:\\comfy", "a.gguf") == "D:\\comfy:a.gguf"
    assert index.generator_name("org/repo", "a-Q8_0.gguf") == "org/repo:a-Q8_0.gguf"
    assert index.generator_name("org/repo", "a.safetensors") == "org/repo"
    assert index.generator_name("a-Q8_0", "a-Q8_0.gguf") == "a-Q8_0"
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


def test_a_remembered_quant_is_the_quant_that_loads(tmp_path, monkeypatch):
    import routes.models as models_route

    snapshot = tmp_path / "models--org--flux1-merge-GGUF" / "snapshots" / "abc"
    snapshot.mkdir(parents = True)
    for quant in ("Q4_K_M", "Q8_0"):
        (snapshot / f"flux1-merge-{quant}.gguf").write_bytes(b"x")
    row = SimpleNamespace(
        id = str(snapshot),
        model_id = "org/flux1-merge-GGUF",
        display_name = "flux1-merge-GGUF",
        path = str(snapshot),
        source = "lmstudio",
        model_format = "gguf",
        partial = False,
        task = IMAGE_TASK,
    )
    monkeypatch.setattr(models_route, "collect_local_models", lambda root, **_: [row])
    monkeypatch.setattr(models_route, "_local_model_task", lambda info: info.task)
    index.invalidate_index()
    try:
        for quant in ("Q4_K_M", "Q8_0"):
            name = index.generator_name("org/flux1-merge-GGUF", f"flux1-merge-{quant}.gguf")
            pick = index.resolve_local_media_model(name, task = IMAGE_TASK)
            assert pick.gguf_filename == f"flux1-merge-{quant}.gguf"
    finally:
        index.invalidate_index()


@pytest.mark.parametrize(
    "path, model_id, edit_only",
    [
        ("/comfy/unet/QwenImageEdit-2511-Q4_K_M.gguf", None, True),
        ("/comfy/unet/flux1-kontext-dev.safetensors", None, True),
        ("/cache/snapshots/abc", "org/Qwen-Image-Edit-GGUF", True),
        ("/edit/unet/sdxl-merge.safetensors", None, False),
        ("/comfy/unet/sdxl-special-edition.safetensors", None, False),
        ("/comfy/unet/Qwen-Image-2.1-Q4_0.gguf", None, False),
    ],
)
def test_local_rows_flag_models_that_only_edit(path, model_id, edit_only):
    from hub.services.models.catalog_classification import local_image_edit_only

    row = SimpleNamespace(path = path, model_id = model_id)
    assert local_image_edit_only(row, IMAGE_TASK) is edit_only
    assert local_image_edit_only(row, "text-generation") is False


def test_cached_rows_flag_models_that_only_edit():
    from hub.schemas.inventory import CachedGgufRepo

    def flag(repo_id, task = IMAGE_TASK):
        return CachedGgufRepo(repo_id = repo_id, task = task).edit_only

    assert flag("org/QwenImageEdit-2511-GGUF")
    assert not flag("org/Qwen-Image-2.1-GGUF")
    assert not flag("org/QwenImageEdit-2511-GGUF", "text-generation")


@pytest.mark.parametrize(
    "files, edit_only",
    [
        (["QwenImageEdit-2511.safetensors"], True),
        (["sdxl-merge.safetensors"], False),
        (["QwenImageEdit-2511-Q4_K_M.gguf", "QwenImageEdit-2511-Q8_0.gguf"], True),
        (["QwenImageEdit-2511-Q4_K_M.gguf", "flux1-merge-Q8_0.gguf"], False),
    ],
)
def test_a_plainly_named_folder_is_judged_by_its_files(tmp_path, files, edit_only):
    from hub.services.models.catalog_classification import local_image_edit_only

    folder = tmp_path / "bundle"
    folder.mkdir()
    for name in files:
        (folder / name).write_bytes(b"x")
    row = SimpleNamespace(path = str(folder), model_id = None)
    assert local_image_edit_only(row, IMAGE_TASK) is edit_only


@pytest.mark.parametrize("stem, edit_only", [("QwenImageEdit-2511", True), ("flux1-merge", False)])
def test_a_cached_gguf_repo_is_judged_by_its_files(tmp_path, monkeypatch, stem, edit_only):
    from huggingface_hub import scan_cache_dir

    from hub.schemas.inventory import CachedGgufRepo
    from hub.services.models import cache_inventory

    repo, sha = tmp_path / "models--org--bundle-GGUF", "a" * 40
    snapshot = repo / "snapshots" / sha
    snapshot.mkdir(parents = True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(sha)
    (snapshot / f"{stem}-Q4_K_M.gguf").write_bytes(b"x" * 64)
    monkeypatch.setattr(cache_inventory, "_cached_row_task", lambda *a, **k: IMAGE_TASK)
    rows = cache_inventory._scan_cached_gguf(
        cache_scans = [scan_cache_dir(tmp_path)], active_hub_cache = tmp_path
    )
    assert [CachedGgufRepo(**row).edit_only for row in rows] == [edit_only]
