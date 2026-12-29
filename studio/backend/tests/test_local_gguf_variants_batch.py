# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The model picker's first open: one request for every on-disk listing, and no repeated slow reads."""

import asyncio
import builtins
import io
import json
import os
import struct
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import core.inference.diffusion_prequant as pq
import hub.routes.inventory as inventory_route
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import audio_cpp_models
from hub.services.models import cache_inventory, local_inventory
from hub.utils import download_manifest, gguf_lookup_tables as glt
from utils import hf_cache_settings
from utils.models import gguf_training
from utils.scan_memo import scan_memo


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(inventory_route.router, prefix = "/api/hub")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(app)


def _gguf(path, arch = "qwen3"):
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    path.parent.mkdir(parents = True, exist_ok = True)
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
    path.write_bytes(header + text("general.architecture") + struct.pack("<I", 8) + text(arch))
    return path


def test_batch_matches_the_single_listing_and_keeps_order(client, tmp_path):
    folders = [str(tmp_path / name) for name in ("b", "a")]
    for folder, quant in zip(folders, ("Q4_K_M", "Q8_0")):
        _gguf(tmp_path / folder / f"model-{quant}.gguf")
    reply = client.post(
        "/api/hub/gguf-variants/local", json = {"targets": [{"repo_id": f} for f in folders]}
    )
    assert reply.status_code == 200
    singles = [
        client.get(
            "/api/hub/gguf-variants",
            params = {
                "repo_id": f,
                "offline": True,
                "prefer_local_cache": True,
                "include_cache_locations": True,
            },
        ).json()
        for f in folders
    ]
    assert reply.json()["results"] == singles
    assert [r["variants"][0]["quant"] for r in singles] == ["Q4_K_M", "Q8_0"]


@pytest.mark.parametrize(
    "error", [inventory_route.HTTPException(status_code = 500, detail = "boom"), OSError("stale")]
)
def test_one_failed_listing_does_not_fail_the_batch(client, tmp_path, monkeypatch, error):
    good = str(tmp_path / "good")
    _gguf(tmp_path / "good" / "model-Q4_K_M.gguf")
    real = inventory_route.get_gguf_variants

    async def flaky(repo_id, **kwargs):
        assert kwargs["offline"] is True and kwargs["prefer_local_cache"] is True
        if repo_id == "org/bad":
            raise error
        return await real(repo_id = repo_id, **kwargs)

    monkeypatch.setattr(inventory_route, "get_gguf_variants", flaky)
    results = client.post(
        "/api/hub/gguf-variants/local",
        json = {"targets": [{"repo_id": "org/bad"}, {"repo_id": good}]},
    ).json()["results"]
    assert results[0] is None
    assert results[1]["variants"][0]["quant"] == "Q4_K_M"


def test_stalled_listings_do_not_hold_back_the_finished_ones(client, tmp_path, monkeypatch):
    good = str(tmp_path / "good")
    _gguf(tmp_path / "good" / "model-Q4_K_M.gguf")
    real = inventory_route.get_gguf_variants

    async def stalls(repo_id, **kwargs):
        if repo_id.startswith("org/stalled"):
            await asyncio.sleep(60)
        return await real(repo_id = repo_id, **kwargs)

    monkeypatch.setattr(inventory_route, "get_gguf_variants", stalls)
    monkeypatch.setattr(inventory_route, "_LOCAL_VARIANTS_TIMEOUT_S", 1.0)
    targets = [good] + [f"org/stalled-{i}" for i in range(25)]
    results = client.post(
        "/api/hub/gguf-variants/local", json = {"targets": [{"repo_id": t} for t in targets]}
    ).json()["results"]
    assert results[0]["variants"][0]["quant"] == "Q4_K_M"
    assert results[1:] == [None] * 25


def _text(value):
    return struct.pack("<Q", len(value)) + value.encode()


def _chat_gguf(path):
    tokens = [f"token{i}" for i in range(100_000)]
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 2)
        + _text("general.architecture")
        + struct.pack("<I", 8)
        + _text("qwen3")
        + _text("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, len(tokens))
        + b"".join(map(_text, tokens))
        + _text("token_embd.weight")
        + struct.pack("<I2QIQ", 2, 64, 32, 1, 0)
    )


def _cached(hub, repo_id, filename, write):
    repo, revision = hub / f"models--{repo_id.replace('/', '--')}", "0123456789" * 4
    write(repo / "snapshots" / revision / filename)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(revision)


@pytest.fixture
def bytes_read(monkeypatch):
    sizes = []

    class Counted(io.FileIO):
        def readinto(self, buffer):
            size = super().readinto(buffer)
            sizes.append(size or 0)
            return size

        def readall(self):
            data = super().readall()
            sizes.append(len(data))
            return data

    real = builtins.open

    def counting(
        file,
        mode = "r",
        *args,
        **kwargs,
    ):
        if mode == "rb" and str(file).endswith("Chat-Q4_K_M.gguf"):
            return io.BufferedReader(Counted(file))
        return real(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting)
    return sizes


@pytest.mark.parametrize("cached", [True, False], ids = ["hub cache", "own folder"])
def test_opening_the_picker_reads_no_tokenizer(client, tmp_path, monkeypatch, bytes_read, cached):
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setitem(hf_cache_settings._EXPLICIT_CACHE_ENV, "HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(local_inventory, "studio_root", lambda: tmp_path)
    monkeypatch.setattr(gguf_training.sys, "platform", "linux")
    if cached:
        _cached(hub, "org/Chat-GGUF", "Chat-Q4_K_M.gguf", _chat_gguf)
    else:
        _chat_gguf(tmp_path / "models" / "Chat-GGUF" / "Chat-Q4_K_M.gguf")
    # A downloaded voice makes the cached list look for voices in every repo.
    voice = "Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf"
    _cached(hub, "audio-cpp/audio.cpp-gguf", voice, lambda path: _gguf(path, "audiocpp"))
    audio_cpp_models.forget()
    cache_inventory.invalidate_hf_cache_scans()
    listed = client.get("/api/hub/cached-gguf").json()["cached"]
    assert ("org/Chat-GGUF" in [row["repo_id"] for row in listed]) is cached
    rows = client.get("/api/hub/local", params = {"models_dir": str(tmp_path / "models")}).json()
    ours = [m for m in rows["models"] if m["path"].startswith(str(tmp_path))]
    (row,) = [m for m in ours if m["task"] == "text-generation"]
    assert row["capabilities"]["can_train"] is True
    (listing,) = client.post(
        "/api/hub/gguf-variants/local",
        json = {"targets": [{"repo_id": row["model_id"] or row["id"], "local_path": row["path"]}]},
    ).json()["results"]
    assert [v["quant"] for v in listing["variants"]] == ["Q4_K_M"]
    assert 0 < sum(bytes_read) < 1_000_000
    cache_inventory.invalidate_hf_cache_scans()
    audio_cpp_models.forget()


def test_batch_size_is_bounded(client):
    targets = [{"repo_id": "org/model"}] * 257
    reply = client.post("/api/hub/gguf-variants/local", json = {"targets": targets})
    assert reply.status_code == 422


def test_state_dir_is_listed_once_per_scan(tmp_path, monkeypatch):
    (tmp_path / "models--org--m--variant--q4.json").write_text("{}")
    listed = []
    real = os.listdir
    monkeypatch.setattr(os, "listdir", lambda p: listed.append(p) or real(p))
    with scan_memo():
        first = download_manifest._state_json_names(tmp_path)
        assert download_manifest._state_json_names(tmp_path) == first
    assert first == (("models--org--m--variant--q4.json", "models--org--m--variant--q4"),)
    assert len(listed) == 1
    # Outside a scan every call sees the directory as it is now.
    (tmp_path / "models--org--m--variant--q8.json").write_text("{}")
    assert len(download_manifest._state_json_names(tmp_path)) == 2


@pytest.fixture
def saved_headers(tmp_path, monkeypatch):
    path = tmp_path / "saved" / "headers.json"
    monkeypatch.setattr(glt, "_saved_file", lambda: str(path))

    def restart():
        glt._LOCAL_CACHE.clear()
        monkeypatch.setattr(glt, "_saved", None)

    restart()
    yield path, restart
    glt._LOCAL_CACHE.clear()


def _count_scans(monkeypatch):
    scans = []
    real = glt._scan_shards
    monkeypatch.setattr(glt, "_scan_shards", lambda *a, **k: scans.append(a) or real(*a, **k))
    return scans


def test_lazy_header_answer_survives_a_restart_until_the_file_changes(
    tmp_path, saved_headers, monkeypatch
):
    path, restart = saved_headers
    model = _gguf(tmp_path / "m.gguf", "gemma4")
    scans = _count_scans(monkeypatch)
    first = glt.local_lookup_info(str(model))
    restart()
    assert glt.local_lookup_info(str(model)) == first == ("gemma4", 0)
    assert len(scans) == 1
    os.utime(model, ns = (1, 1))
    glt.local_lookup_info(str(model))
    assert len(scans) == 2
    assert "m.gguf" not in path.read_text()


@pytest.mark.parametrize("damage", ["{", "[]", '{"schema": "old", "entries": {}}', "null"])
def test_unusable_saved_headers_are_read_again(tmp_path, saved_headers, monkeypatch, damage):
    path, restart = saved_headers
    model = _gguf(tmp_path / "m.gguf", "gemma4")
    glt.local_lookup_info(str(model))
    path.write_text(damage)
    restart()
    scans = _count_scans(monkeypatch)
    assert glt.local_lookup_info(str(model)) == ("gemma4", 0)
    assert len(scans) == 1
    assert json.loads(path.read_text())["entries"]


def test_a_new_size_threshold_drops_saved_headers(tmp_path, saved_headers, monkeypatch):
    _path, restart = saved_headers
    model = _gguf(tmp_path / "m.gguf", "gemma4")
    glt.local_lookup_info(str(model))
    restart()
    monkeypatch.setattr(glt, "LAZY_READ_AUTO_MIN_BYTES", 1)
    scans = _count_scans(monkeypatch)
    glt.local_lookup_info(str(model))
    assert len(scans) == 1


def test_cheap_architectures_are_not_saved(tmp_path, saved_headers):
    path, _restart = saved_headers
    glt.local_lookup_info(str(_gguf(tmp_path / "m.gguf", "qwen3")))
    assert not path.exists()


def test_prequant_probe_skips_torchao_when_no_hosted_repo_is_cached(tmp_path, monkeypatch):
    monkeypatch.delenv(pq.PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.setattr(pq, "_twin_cache_roots", lambda _dir: (str(tmp_path), None))
    asked = []
    monkeypatch.setattr(
        pq, "usable_prequant_source", lambda fam, scheme, **k: asked.append(scheme) or None
    )
    base = "black-forest-labs/FLUX.2-klein-4B"
    before = "torchao" in sys.modules
    assert pq.cached_prequant_stands_in(base) is False
    assert asked == []
    assert ("torchao" in sys.modules) is before

    from core.inference.diffusion_families import detect_family, family_prequant_repo

    fam = detect_family(base)
    hosted = {
        repo
        for scheme, _repo in fam.prequant_repos
        if (repo := family_prequant_repo(fam, scheme, base_repo = base))
    }
    assert hosted
    for repo in hosted:
        (tmp_path / f"models--{repo.replace('/', '--')}").mkdir()
    pq.cached_prequant_stands_in(base)
    assert asked
