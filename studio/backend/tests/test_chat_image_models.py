# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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


ARCHS = {"QwenImage": b"qwen_image", "Qwen2.5": b"qwen2", "t5xxl": b"t5encoder"}


def _write(path):
    path.parent.mkdir(parents = True, exist_ok = True)
    if path.suffix == ".gguf":
        key = b"general.architecture"
        arch = next((a for n, a in ARCHS.items() if n in path.name), b"flux")
        head = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + struct.pack("<Q", len(key)) + key
        head += struct.pack("<IQ", 8, len(arch)) + arch
        head += struct.pack("<Q", 1) + b"x" + struct.pack("<IQIQ", 1, 2, 0, 0)
        path.write_bytes(head + b"\0" * 64)
    elif path.suffix == ".safetensors":
        header = json.dumps({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    else:
        unet = ["diffusers", "UNet2DConditionModel"]
        path.write_text(json.dumps({"_class_name": "StableDiffusionXLPipeline", "unet": unet}))


@pytest.fixture
def library(tmp_path, monkeypatch):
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
    lower = library("b/sdxl-merge.safetensors")
    two_files = not lower.with_name("sdxl-Merge.safetensors").exists()
    if two_files:
        library("b/sdxl-Merge.safetensors")
    library("quants", "flux1-merge-Q4_K_M.gguf", "flux1-merge-Q8_0.gguf")
    library("lone", "sdxl-only.safetensors")
    library(
        "pipe",
        "model_index.json",
        "unet/config.json",
        "unet/diffusion_pytorch_model.safetensors",
    )
    models = chat_models.chat_image_models()
    assert len(models) == 6 + two_files
    for model in models:
        name = chat_models.generator_name(model.pick.model_path, model.pick.gguf_filename)
        assert chat_models.resolve_chat_image_model(name) == model.pick


def test_models_that_only_edit_are_left_out_file_by_file(tmp_path, library):
    library("QwenImageEdit-2511.safetensors")
    library("bundle", "QwenImageEdit-2511.safetensors")
    mixed = library("mixed", "flux1-merge-Q4_K_M.gguf", "QwenImageEdit-2511-Q8_0.gguf")
    assert _files() == [(str(mixed), "flux1-merge-Q4_K_M.gguf")]


def test_a_base_repo_cached_for_its_configs_is_not_listed(library):
    base = library("base", "model_index.json", "unet/config.json", repo_id = "org/sdxl-base")
    assert _files() == []
    _write(base / "unet/diffusion_pytorch_model.safetensors")
    index.invalidate_index()
    assert _files() == [(str(base), "")]


@pytest.mark.parametrize("repo_id", [None, "org/flux1-bundle-GGUF"])
def test_a_text_model_packed_beside_an_image_model_is_not_listed(library, monkeypatch, repo_id):
    files = ("flux1-merge-Q4_K_M.gguf", "Qwen2.5-7B-Instruct-Q8_0.gguf", "t5xxl-Q8_0.gguf")
    folder = library("flux1-bundle", *files, repo_id = repo_id)
    monkeypatch.setattr(
        chat_models,
        "_cached_repo_file",
        lambda path, name: folder / name if path == repo_id else None,
    )
    if repo_id:
        monkeypatch.setattr(index, "_gguf_load_path", lambda *a: repo_id)
        monkeypatch.setattr(index, "_loader_can_open", lambda *a: True)
    assert _files() == [(repo_id or str(folder), "flux1-merge-Q4_K_M.gguf")]


def test_folders_that_differ_by_case_are_two_models_when_one_is_loaded(library):
    folders = [library(f"{name}/sdxl-merge.safetensors").parent for name in ("Set", "set")]
    if folders[0].samefile(folders[1]):
        pytest.skip("this filesystem ignores case")
    status = {
        "loaded": True,
        "repo_id": str(folders[1]),
        "gguf_filename": "sdxl-merge.safetensors",
        "model_kind": "single_file",
    }
    picks = [m.pick for m in chat_models.chat_image_models()]
    loaded = [p.model_path for p in picks if index.resident_is_pick(status, p.model_id, p)]
    assert loaded == [str(folders[1])]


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


def test_a_hub_checkpoint_the_scan_cannot_classify_comes_back(tmp_path, library, monkeypatch):
    import core.inference.diffusion as diffusion

    snapshot = tmp_path / "models--org--sdxl-merge/snapshots/abc"
    _write(snapshot / "sdxl-merge.safetensors")
    (snapshot.parent.parent / "refs").mkdir()
    (snapshot.parent.parent / "refs/main").write_text("abc")
    monkeypatch.setattr(diffusion, "hub_cache_dir", lambda: str(tmp_path))
    assert _files() == []
    image = swap.StudioImage("unsloth", render = None)
    asyncio.run(image.prepare("org/sdxl-merge:sdxl-merge.safetensors"))
    pick = image._prepared[1]
    assert (pick.model_path, pick.gguf_filename) == ("org/sdxl-merge", "sdxl-merge.safetensors")
    with pytest.raises(swap.SwapUnavailable, match = "no downloaded image model matches"):
        asyncio.run(image.prepare("org/sdxl-merge:gone.safetensors"))


@pytest.mark.parametrize("share", ["\\\\host\\share", "//host/share"])
def test_a_network_path_named_as_a_repo_file_is_never_probed(library, monkeypatch, share):
    probed = []
    monkeypatch.setattr(chat_models, "_cached_repo_file", lambda *a: probed.append(a))
    assert chat_models.resolve_chat_image_model(f"org/repo:{share}/x.safetensors") is None
    assert probed == []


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
    status = status if isinstance(status, dict) else status.model_dump()
    assert status["chat_swap_available"] is can_swap
    assert status["chat_swap_model"] == expected


def test_the_edit_list_names_models_that_change_pictures(library, monkeypatch):
    import core.inference.diffusion as diffusion

    library("drawer", "sdxl-only.safetensors")
    library("editor", "flux1-merge-Q4_K_M.gguf")
    real = diffusion._family_workflows
    monkeypatch.setattr(
        diffusion,
        "_family_workflows",
        lambda family: ["edit"] if family.name.startswith("flux") else real(family),
    )
    listed = lambda workflows: [
        m.pick.gguf_filename for m in chat_models.chat_image_models(workflows)
    ]
    assert listed(chat_models.EDITS) == ["flux1-merge-Q4_K_M.gguf"]
    assert listed(chat_models.DRAWS) == ["sdxl-only.safetensors"]


def test_a_model_whose_denoiser_lies_in_its_fp8_repo_is_listed(library, monkeypatch):
    from core.inference import diffusion_prequant

    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", "1")
    repo = "unsloth/Z-Image-Turbo"
    folder = library("base", "transformer/config.json", repo_id = repo)
    pipeline = {
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "ZImageTransformer2DModel"],
    }
    (folder / "model_index.json").write_text(json.dumps(pipeline))
    assert _files() == []
    monkeypatch.setattr(diffusion_prequant, "cached_prequant_stands_in", lambda name: name == repo)
    index.invalidate_index()
    assert _files() == [(repo, "")]


def _fp8_repo_on_disk(library, monkeypatch, model, store, pipeline, transformer):
    from core.inference import diffusion_prequant

    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", "1")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    folder = library(store, "transformer/config.json", repo_id = store)
    index_file = {"_class_name": pipeline, "transformer": ["diffusers", transformer]}
    (folder / "model_index.json").write_text(json.dumps(index_file))
    whole = [True]
    monkeypatch.setattr(
        diffusion_prequant,
        "cached_prequant_stands_in",
        lambda name: whole[0] and name in (store, model),
    )
    return whole


QWEN_TURBO = (
    "Qwen/Qwen-Image-2.1-Turbo",
    "unsloth/Qwen-Image-2.1-Turbo-FP8",
    "QwenImage21Pipeline",
    "QwenImage21Transformer2DModel",
)
MOSS = ("MOSSImagePipeline", "MOSSImageTransformer")


@pytest.mark.parametrize(
    "model, store, pipeline, transformer, edits",
    [
        (*QWEN_TURBO, True),
        ("OpenMOSS-Team/MOSS-Image-SFT", "unsloth/MOSS-Image-SFT-FP8", *MOSS, False),
        ("OpenMOSS-Team/MOSS-Image-Base", "unsloth/MOSS-Image-Base-FP8", *MOSS, False),
    ],
)
def test_a_model_of_which_only_the_fp8_repo_is_on_disk_is_in_every_list(
    library, monkeypatch, model, store, pipeline, transformer, edits
):
    from core.inference import peer_image_models
    from routes.inference import chat_image_model_list

    whole = _fp8_repo_on_disk(library, monkeypatch, model, store, pipeline, transformer)
    for edit_list in {False, edits}:
        rows = asyncio.run(chat_image_model_list("u", False, edits = edit_list)).models
        assert [(m.repo_id, m.model_path, m.model_kind) for m in rows] == [
            (model, model, "pipeline")
        ]
    peers = peer_image_models._listed()
    assert [pick.model_path for _label, pick in peers.values()] == [model]
    for name in (model, store):
        assert swap.resolve_swap_pick(name).model_path == model

    with monkeypatch.context() as no_mirror:
        no_mirror.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
        assert not chat_models.chat_image_models()
    whole[0] = False
    assert not chat_models.chat_image_models()


def test_a_model_with_files_of_its_own_and_an_fp8_repo_is_one_row(library, monkeypatch):
    model, store, pipeline, transformer = QWEN_TURBO
    _fp8_repo_on_disk(library, monkeypatch, model, store, pipeline, transformer)
    folder = library(
        "full",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
        repo_id = model,
    )
    index_file = {"_class_name": pipeline, "transformer": ["diffusers", transformer]}
    (folder / "model_index.json").write_text(json.dumps(index_file))
    (row,) = chat_models.chat_image_models(chat_models.EDITS)
    assert (row.repo_id, row.pick.model_path) == (model, str(folder))


def test_a_folder_of_ones_own_never_becomes_a_repo_id(library, monkeypatch):
    from core.inference import diffusion_prequant

    folder = library("Z-Image-Turbo", "transformer/config.json")
    pipeline = {"_class_name": "ZImagePipeline", "transformer": ["diffusers", "X"]}
    (folder / "model_index.json").write_text(json.dumps(pipeline))
    monkeypatch.setattr(diffusion_prequant, "cached_prequant_stands_in", lambda name: True)
    monkeypatch.setattr(chat_models, "_loads_for_chat", lambda pick, workflows: True)
    index.invalidate_index()
    assert "Z-Image-Turbo" not in [path for path, _ in _files()]


def test_a_failed_engine_probe_hides_no_model(library, monkeypatch):
    from core.inference import media_locality

    def broken(*args, **kwargs):
        raise OSError("probe failed")

    folder = library("quants", "flux1-merge-Q4_K_M.gguf")
    monkeypatch.setattr(media_locality, "predicted_engine", broken)
    assert _files() == [(str(folder), "flux1-merge-Q4_K_M.gguf")]


def test_a_checkpoint_only_pytorch_runs_is_not_listed_without_it(library, monkeypatch):
    from core.inference import diffusion_engine_router, torch_free

    library("fp8", "flux1-dev-fp8.safetensors")
    gguf = library("quants", "flux1-merge-Q4_K_M.gguf")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", raising = False)
    monkeypatch.setattr(torch_free, "torch_absent", lambda: True)
    cpu = SimpleNamespace(backend = "cpu", device = "cpu")
    monkeypatch.setattr(diffusion_engine_router, "resolve_diffusion_device_target", lambda: cpu)
    assert _files() == [(str(gguf), "flux1-merge-Q4_K_M.gguf")]


KLEIN_2 = "flux-2-klein-4b-Q4_K_M.gguf"
KLEIN_3 = "flux-3-image-klein-Q4_K_M.gguf"


@pytest.mark.parametrize(
    "engine, installed, gguf_native_only, listed",
    [
        ("sd_cpp", True, False, {KLEIN_3}),
        # Without the binary the load can fall back to PyTorch, but not on a PC without a GPU.
        ("sd_cpp", False, False, {KLEIN_2, KLEIN_3}),
        ("sd_cpp", False, True, {KLEIN_3}),
        ("diffusers", True, True, {KLEIN_2, KLEIN_3}),
        ("mlx", True, False, {KLEIN_2, KLEIN_3}),
    ],
)
def test_the_edit_list_goes_by_the_engine_that_opens_the_file(
    library, monkeypatch, engine, installed, gguf_native_only, listed
):
    from core.inference import diffusion_engine_router as router, media_locality, torch_free

    library("klein", KLEIN_2, KLEIN_3)
    monkeypatch.setattr(media_locality, "predicted_engine", lambda *a, **k: engine)
    monkeypatch.setattr(router, "native_binary_installed", lambda **_: installed)
    monkeypatch.setattr(router, "host_runs_gguf_native_only", lambda: gguf_native_only)
    monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
    files = lambda workflows: {
        m.pick.gguf_filename for m in chat_models.chat_image_models(workflows)
    }
    assert files(chat_models.EDITS) == listed
    everything = {KLEIN_2, KLEIN_3}
    assert files(chat_models.DRAWS) == everything
    assert files(chat_models.DRAWS | chat_models.EDITS) == everything


def test_the_edit_list_says_how_many_pictures_each_model_takes(library, monkeypatch):
    from core.inference import media_locality

    most = {
        "flux1-kontext-dev-Q4_K_M.gguf": 1,
        "qwen-image-edit-Q4_K_M.gguf": 1,
        "qwen-image-edit-2511-Q4_K_M.gguf": 3,
        KLEIN_2: 4,
        KLEIN_3: 10,
    }
    library("editors", *most)
    monkeypatch.setattr(media_locality, "predicted_engine", lambda *a, **k: "diffusers")
    counts = lambda workflows: {
        m.pick.gguf_filename: m.max_condition_images
        for m in chat_models.chat_image_models(workflows)
    }
    assert counts(chat_models.EDITS) == most
    assert set(counts(chat_models.DRAWS).values()) == {None}


def test_the_edit_list_leaves_out_models_that_split_a_picture_into_layers(library):
    library("layers", "Qwen-Image-Layered-Q4_K_M.gguf")
    listed = lambda workflows: [
        m.pick.gguf_filename for m in chat_models.chat_image_models(workflows)
    ]
    assert listed(chat_models.EDITS) == []
    assert listed(chat_models.DRAWS | chat_models.EDITS) == ["Qwen-Image-Layered-Q4_K_M.gguf"]
