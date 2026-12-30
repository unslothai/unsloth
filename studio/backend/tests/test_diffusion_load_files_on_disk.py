# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The load keeps no room for a download only when every file it needs is on the disk."""

from __future__ import annotations

import types

import pytest

from core.inference import diffusion as D

from .test_diffusion_backend import _run_te_load, _stub_te_run_load

SHA = "a" * 40
GGUF, BASE, TE, DIT = "org/model-GGUF", "org/base", "org/encoder", "org/int8"
NEEDED = {
    (GGUF, "m.gguf"): 40,
    (BASE, "model_index.json"): 3,
    (BASE, "text_encoder/model-00001-of-00002.safetensors"): 20,
    (BASE, "text_encoder/model-00002-of-00002.safetensors"): 21,
    (BASE, "vae/diffusion_pytorch_model.safetensors"): 10,
    (TE, "te-int8.safetensors"): 9,
    (DIT, "dit-int8.safetensors"): 30,
}


@pytest.fixture
def cache(monkeypatch, tmp_path):
    from huggingface_hub import constants

    live, other = tmp_path / "live", tmp_path / "other"
    monkeypatch.setattr(D, "hub_cache_dir", lambda: str(live))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(other))

    def put(
        repo,
        name,
        size,
        root = live,
    ):
        folder = root / f"models--{repo.replace('/', '--')}"
        (folder / "refs").mkdir(parents = True, exist_ok = True)
        (folder / "refs" / "main").write_text(SHA)
        path = folder / "snapshots" / SHA / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"x" * size)
        return path

    return types.SimpleNamespace(put = put, other = other)


def _asked(
    monkeypatch,
    *,
    kind = "gguf",
    listed = True,
    overrides = None,
    **request,
):
    """What ``_run_load`` answers when the memory check asks whether all files are there."""
    _stub_te_run_load(
        monkeypatch,
        base = BASE,
        base_bytes = 0,
        cache = {},
        file_bytes = {},
        dit_prequant = (DIT, "dit-int8.safetensors", 30),
    )
    monkeypatch.setattr(
        D.DiffusionBackend,
        "_te_prequant_plan_files",
        lambda *a, **k: {"text_encoder_2": (TE, [("te-int8.safetensors", 9)])},
    )
    monkeypatch.setattr(D.DiffusionBackend, "_plan_component_overrides", lambda *a, **k: overrides)
    base = {name: size for (repo, name), size in NEEDED.items() if repo == BASE}

    def estimate(*_a, resident_file_sizes_out, file_sizes_out, revisions_out, **_k):
        if not listed:
            return 0, []
        file_sizes_out[BASE] = base
        revisions_out[BASE] = SHA
        if kind == "gguf":
            resident_file_sizes_out.append(("m.gguf", 40))
        resident_file_sizes_out.extend((n, s) for n, s in base.items() if "/" in n)
        return 0, list(base)

    monkeypatch.setattr(D.DiffusionBackend, "_estimate_download_bytes", staticmethod(estimate))
    answers = []
    monkeypatch.setattr(
        D.DiffusionBackend,
        "declared_footprint_shortfall",
        lambda self, *a, all_on_disk, **k: answers.append(all_on_disk()),
    )
    if kind == "gguf":
        request.update(repo_id = GGUF, gguf_filename = "m.gguf")
    else:
        request.update(repo_id = BASE)
    _run_te_load(monkeypatch, lambda _backend: None, model_kind = kind, **request)
    return answers


def _fill(cache, skip = None):
    for (repo, name), size in NEEDED.items():
        if (repo, name) != skip:
            cache.put(repo, name, size)


@pytest.mark.parametrize("kind", ["gguf", "pipeline"])
def test_yes_when_every_file_is_there(monkeypatch, cache, kind):
    _fill(cache)
    assert _asked(monkeypatch, kind = kind) == [True]


@pytest.mark.parametrize("half", [False, True], ids = ["missing", "half there"])
@pytest.mark.parametrize("needed", NEEDED, ids = lambda key: key[1])
def test_no_when_one_file_is_not(monkeypatch, cache, needed, half):
    _fill(cache, skip = needed)
    if half:
        cache.put(*needed, NEEDED[needed] // 2)
    assert _asked(monkeypatch) == [False]


def test_no_when_the_hosted_denoiser_of_a_pipeline_is_missing(monkeypatch, cache):
    _fill(cache, skip = (DIT, "dit-int8.safetensors"))
    assert _asked(monkeypatch, kind = "pipeline") == [False]


def test_no_when_the_hub_listed_nothing(monkeypatch, cache):
    _fill(cache)
    assert _asked(monkeypatch, listed = False) == [False]


def test_no_when_one_repo_is_split_over_two_cache_folders(monkeypatch, cache):
    vae = (BASE, "vae/diffusion_pytorch_model.safetensors")
    _fill(cache, skip = vae)
    cache.put(*vae, NEEDED[vae], root = cache.other)
    assert _asked(monkeypatch) == [False]


@pytest.mark.parametrize("there", [True, False])
def test_a_supplied_encoder_counts(monkeypatch, cache, there):
    from core.inference.diffusion_comfy_components import ComponentFileRef, ComponentOverrides

    _fill(cache)
    if there:
        cache.put("org/own", "te.safetensors", 5)
    ref = ComponentFileRef(
        spec = "org/own/te.safetensors", repo_id = "org/own", filename = "te.safetensors"
    )
    overrides = ComponentOverrides(files = {"text_encoder": ref})
    assert _asked(monkeypatch, overrides = overrides) == [there]


@pytest.mark.parametrize("answer", ["there", "missing", "the Hub does not answer"])
def test_a_lora_counts(monkeypatch, cache, answer):
    from core.inference import diffusion_lora

    def files(*_a, **_k):
        if answer == "the Hub does not answer":
            raise OSError("offline")
        return {"org/lora": ["lora.safetensors"]}

    _fill(cache)
    if answer != "missing":
        cache.put("org/lora", "lora.safetensors", 5)
    monkeypatch.setattr(diffusion_lora, "lora_plan_files", files)
    assert _asked(monkeypatch, loras = [("org/lora", 1.0)]) == [answer == "there"]
