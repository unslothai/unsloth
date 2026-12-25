# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows spells one cached LoRA two ways: a download returns the subfolder with a backslash, a cache hit with "/".
Loaded adapters are matched by path, so both must resolve to the same string."""

from __future__ import annotations

import threading
import types
from pathlib import PureWindowsPath

import pytest

from core.inference import diffusion_lora as dl
from core.inference import video_lora

LORA = "owner/adapter:checkpoints/style.safetensors"
SNAPSHOT = "D:\\hf\\hub\\models--owner--adapter\\snapshots\\abc\\"


def _fetch_as(monkeypatch, *paths):
    left = list(paths)
    monkeypatch.setattr(dl, "_catalog_by_id", lambda: {})
    monkeypatch.setattr(
        dl,
        "hf_hub_download_with_xet_fallback",
        lambda *_a, **_kw: left.pop(0) if len(left) > 1 else left[0],
    )


@pytest.fixture
def two_spellings(monkeypatch):
    monkeypatch.setattr(dl, "Path", PureWindowsPath)
    _fetch_as(
        monkeypatch,
        SNAPSHOT + "checkpoints\\style.safetensors",
        SNAPSHOT + "checkpoints/style.safetensors",
    )


class _Pipe:
    def __init__(self):
        self.calls: list = []

    def load_lora_weights(
        self,
        path,
        adapter_name = None,
    ):
        self.calls.append("load")

    def set_adapters(
        self,
        names,
        adapter_weights = None,
    ):
        self.calls.append("scale")

    def unload_lora_weights(self):
        self.calls.append("unload")


def _loaded(
    family,
    quant = None,
    baked = False,
):
    from core.inference.diffusion import DiffusionBackend

    backend, pipe = DiffusionBackend(), _Pipe()
    state = types.SimpleNamespace(
        pipe = pipe,
        family = types.SimpleNamespace(name = family),
        kind = "pipeline",
        transformer_quant = quant,
        hf_token = None,
        cuda_graphs = (),
    )
    if baked:
        pipe._unsloth_loras = backend._resolve_lora_set(
            [(LORA, 0.8)], family = family, hf_token = None, cancel = threading.Event()
        )
        pipe._unsloth_loras_baked = True
    return backend, state


@pytest.mark.parametrize("family, quant", [("minimax-h3-image", None), ("flux.1", "int8")])
def test_a_lora_merged_at_load_runs_without_a_reload(two_spellings, family, quant):
    backend, state = _loaded(family, quant, baked = True)
    backend._apply_loras(state, [(LORA, 0.8)], threading.Event())
    assert state.pipe.calls == []


def test_a_second_picture_does_not_load_the_lora_again(two_spellings):
    backend, state = _loaded("flux.1")
    backend._apply_loras(state, [(LORA, 0.8)], threading.Event())
    assert state.pipe.calls == ["load", "scale"]
    backend._apply_loras(state, [(LORA, 0.8)], threading.Event())
    assert state.pipe.calls == ["load", "scale"]


def test_a_video_lora_keeps_its_path(two_spellings, monkeypatch):
    # strength_change_files compares these paths: a difference would load the whole model for a new strength.
    monkeypatch.setattr(video_lora, "_fetch_hub_adapter_config", lambda *_a: None)
    monkeypatch.setattr(video_lora, "_unbakeable_feature", lambda _path: None)
    first, second = (
        video_lora.resolve([(LORA, w)], family = None, hf_token = None)[0] for w in (0.8, 0.5)
    )
    assert first[1] == second[1]


def test_both_files_of_a_two_expert_lora_keep_their_path(monkeypatch):
    monkeypatch.setattr(dl, "Path", PureWindowsPath)
    names = ("pair/high.safetensors", "pair/low.safetensors")
    _fetch_as(
        monkeypatch,
        *(SNAPSHOT + n.replace("/", "\\") for n in names),
        *(SNAPSHOT + n for n in names),
    )
    entry = dl.LoraCatalogEntry(
        id = "pair",
        display_name = "pair",
        source = "hub",
        fmt = "safetensors",
        repo_id = "owner/adapter",
        weight_name = names[0],
        weight_name_2 = names[1],
    )
    first, second = (dl.resolve_one("pair", 1.0, catalog = {"pair": entry}) for _ in range(2))
    assert (first.path, first.path_2) == (second.path, second.path_2)


def test_the_hub_cache_gives_one_path(tmp_path, monkeypatch):
    # The real Hub functions over a made-up cache: on Windows they return the two spellings by themselves.
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    repo, name = LORA.split(":")
    root = tmp_path / "models--owner--adapter"
    commit = "a" * 40
    file = root / "snapshots" / commit / "checkpoints" / "style.safetensors"
    file.parent.mkdir(parents = True)
    file.write_bytes(b"adapter")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(commit)
    downloaded = hf_hub_download(repo, name, cache_dir = str(tmp_path), local_files_only = True)
    cached = try_to_load_from_cache(repo, name, cache_dir = str(tmp_path))
    _fetch_as(monkeypatch, downloaded, cached)
    assert dl.resolve_one(LORA, 1.0).path == dl.resolve_one(LORA, 1.0).path == str(file)
