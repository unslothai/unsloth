# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vision off fetches no image projector on a Hub load, and a companion fetch shows its progress (#25055).

The real companion lookups run on a fake Hub cache; only the listing, the header range read, the
transfer and the llama-server spawn are stand-ins."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

import core.inference.diffusion_compat as diffusion_compat
import core.inference.llama_cpp as llama_cpp
from .test_mmproj_placement_policy import GIB, _backend, _launch

REPO = "org/Muse-GGUF"
MODEL, F16, Q8, Q4 = "Muse-Q4_K_S.gguf", "mmproj-F16.gguf", "mmproj-Q8_0.gguf", "mmproj-Q4_K_M.gguf"
MTP = "mtp-Muse.gguf"
IMAGE, AUDIO, BOTH = (True, None), (None, True), (True, True)
# 6 GiB of weights and a 1 GiB projector: tight on the first card, roomy on the second.
TIGHT, ROOMY = [(0, 7_600, 8_192)], [(0, 40_000, 48_000)]


def _projector(path: Path, declares) -> bytes:
    from gguf import GGUFWriter

    writer = GGUFWriter(str(path), "clip")
    for key, value in zip(("clip.has_vision_encoder", "clip.has_audio_encoder"), declares):
        if value is not None:
            writer.add_bool(key, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    return path.read_bytes()


def _offline(*_a, **_kw):
    raise OSError("offline")


def _hub(
    tmp_path,
    monkeypatch,
    *,
    declares,
    cached,
    memory = TIGHT,
    header = True,
    names = (),
):
    """(backend, model path, transferred file names, header reads)."""
    for name in (
        "LLAMA_ARG_MMPROJ",
        "UNSLOTH_MMPROJ_SMALL_SIBLING",
        "UNSLOTH_MMPROJ_DRAFTER_FLOOR",
    ):
        monkeypatch.delenv(name, raising = False)
    snapshot = tmp_path / "hub" / "models--org--Muse-GGUF" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    backend, plain = _backend(tmp_path, memory = memory)
    model = snapshot / MODEL
    model.write_bytes(plain.read_bytes())
    head = _projector(tmp_path / "head.gguf", declares)
    if cached:
        (snapshot / F16).write_bytes(head)
        os.truncate(snapshot / F16, GIB)
    transferred, probed = [], []

    def transfer(_repo, name, _token, **_kw):
        transferred.append(name)
        (snapshot / name).write_bytes(head)
        return str(snapshot / name)

    def read_header(_repo, name, _token, **_kw):
        probed.append(name)
        return head if header else b""

    monkeypatch.setattr(
        llama_cpp, "_companion_repo_files", lambda *_a: [MODEL, F16, Q8, Q4, *names]
    )
    monkeypatch.setattr(llama_cpp, "hf_hub_download_with_xet_fallback", transfer)
    monkeypatch.setattr(diffusion_compat, "_read_gguf_header", read_header)
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", _offline)
    backend._remote_non_chat_gguf_refusal = lambda **_kw: None
    backend._verified_cached_gguf = lambda *_a, **_kw: str(model)
    backend._download_gguf = lambda **_kw: str(model)
    backend._resolve_launch_mmproj_path = lambda *, mmproj_path = None, **_kw: mmproj_path
    return backend, model, transferred, probed


def _load(
    backend,
    model,
    *,
    vision_off,
    spec = "off",
):
    return _launch(
        backend,
        model,
        hf_repo = REPO,
        hf_variant = "Q4_K_S",
        disable_vision = vision_off,
        speculative_type = spec,
    )["cmd"]


@pytest.mark.parametrize("before", [None, "vision on, roomy", "vision off"])
def test_cached_projector_vision_off_fetches_no_smaller_one(tmp_path, monkeypatch, before):
    """The report: a cached F16, a card near its limit, Vision off. First load, a reload after the
    switch, and a second load of the same intent."""
    backend, model, transferred, _ = _hub(tmp_path, monkeypatch, declares = IMAGE, cached = True)
    if before:
        tight = backend._get_gpu_free_memory
        if "on" in before:
            backend._get_gpu_free_memory = lambda *_a, **_kw: [(0, 40_000)]
        _load(backend, model, vision_off = before == "vision off")
        backend._get_gpu_free_memory = tight
        backend._process = None

    cmd = _load(backend, model, vision_off = True)

    assert transferred == []
    assert "--mmproj" not in cmd
    assert backend._vision_disabled_by_user is True


@pytest.mark.parametrize("declares", [IMAGE, BOTH])
def test_uncached_image_projector_is_not_fetched_with_vision_off(tmp_path, monkeypatch, declares):
    """Nothing cached (an API load of a plain quant): the header decides, not a 1 GB transfer."""
    backend, model, transferred, probed = _hub(
        tmp_path, monkeypatch, declares = declares, cached = False, memory = ROOMY
    )

    cmd = _load(backend, model, vision_off = True)

    assert (transferred, probed) == ([], [F16])
    assert "--mmproj" not in cmd
    # The model still has a projector, so the UI keeps pointing at the Vision switch.
    assert backend._vision_disabled_by_user is True


@pytest.mark.parametrize("declares,header", [(AUDIO, True), (AUDIO, False), (IMAGE, False)])
def test_audio_or_unreadable_projector_is_still_fetched(tmp_path, monkeypatch, declares, header):
    """An audio encoder keeps working with Vision off; a failed probe never costs it."""
    backend, model, transferred, _ = _hub(
        tmp_path, monkeypatch, declares = declares, cached = False, memory = ROOMY, header = header
    )

    cmd = _load(backend, model, vision_off = True)

    assert transferred == [F16]
    assert ("--mmproj" in cmd) is (declares is AUDIO)


def test_audio_projector_still_steps_down_when_vram_is_tight(tmp_path, monkeypatch):
    backend, model, transferred, _ = _hub(tmp_path, monkeypatch, declares = AUDIO, cached = True)

    assert "--mmproj" in _load(backend, model, vision_off = True)
    assert transferred == [Q4]


def test_vision_on_is_unchanged(tmp_path, monkeypatch):
    backend, model, transferred, probed = _hub(tmp_path, monkeypatch, declares = IMAGE, cached = False)

    assert "--mmproj" in _load(backend, model, vision_off = False)
    assert probed == []
    assert transferred[0] == F16


def test_load_progress_reports_a_companion_download(tmp_path, monkeypatch):
    """Vision on and a smaller projector needed: the load shows the transfer, also while the
    previous model is still up and healthy."""
    backend, model, _, _ = _hub(tmp_path, monkeypatch, declares = IMAGE, cached = True)
    key, size, seen = "b" * 64, 1_000_000, []
    blobs = model.parents[2] / "blobs"
    blobs.mkdir()
    (blobs / f"{key}.00000000.incomplete").write_bytes(b"x" * size)
    os.utime(blobs / f"{key}.00000000.incomplete", (1, 1))

    def sizes(_self, repo, names, **_kw):
        assert (repo, names) == (REPO, [Q4])
        lfs = SimpleNamespace(sha256 = key)
        return [SimpleNamespace(path = Q4, size = size, blob_id = "c" * 40, lfs = lfs)]

    def transfer(_repo, name, _token, **_kw):
        (blobs / f"{key}.12345678.incomplete").write_bytes(b"x" * (size // 4))
        backend._healthy = True
        seen.append(backend.load_progress())
        raise OSError("network down")

    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", sizes)
    monkeypatch.setattr(llama_cpp, "hf_hub_download_with_xet_fallback", transfer)
    backend._process = SimpleNamespace(pid = os.getpid(), poll = lambda: None, args = [])
    backend._kill_process = lambda *_a, **_kw: setattr(backend, "_process", None)

    _load(backend, model, vision_off = False)

    assert seen == [
        {
            "phase": "downloading",
            "bytes_loaded": size // 4,
            "bytes_total": size,
            "fraction": 0.25,
            "file": Q4,
        }
    ]
    # A failed fetch does not leave the bar up.
    assert (backend.load_progress() or {}).get("phase") != "downloading"


def test_companion_download_counts_shards(tmp_path, monkeypatch):
    names = ["mtp-00001-of-00002.gguf", "mtp-00002-of-00002.gguf"]
    infos = [
        SimpleNamespace(path = names[1], size = 300, blob_id = "c" * 40, lfs = None),
        SimpleNamespace(
            path = names[0], size = 700, blob_id = "d" * 40, lfs = SimpleNamespace(sha256 = "e" * 64)
        ),
    ]
    monkeypatch.setattr(
        huggingface_hub.HfApi, "get_paths_info", lambda _self, _repo, _paths, **_kw: infos
    )
    blobs = tmp_path / "models--org--Muse-GGUF" / "blobs"
    blobs.mkdir(parents = True)

    fetch = llama_cpp._CompanionDownload(REPO, names, None, str(tmp_path))
    assert fetch.progress()["bytes_loaded"] == 0
    (blobs / ("e" * 64 + ".incomplete")).write_bytes(b"x" * 350)
    assert fetch.progress()["bytes_loaded"] == 350
    fetch.file_done()
    assert fetch.progress()["bytes_loaded"] == 700
    (blobs / ("c" * 40)).write_bytes(b"x" * 300)
    assert fetch.progress()["fraction"] == 1.0


def test_unsized_companion_download_still_names_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", _offline)

    progress = llama_cpp._CompanionDownload(REPO, [Q8], None, str(tmp_path)).progress()
    assert (progress["phase"], progress["bytes_total"], progress["file"]) == ("downloading", 0, Q8)
