# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace

import huggingface_hub
import pytest

import core.inference.llama_cpp as lc
import utils.hf_cache_settings as hf_cache_settings
from core.inference.engram_tables import EngramTable
from core.inference.llama_cpp import GgufLoadIntent
from hub.services.models import gguf_variants
from hub.utils.download_manifest import ExpectedFile, write_manifest
from utils.models.model_config import ModelConfig

from .test_llama_cpp_placement import _backend, _launch, _write_gguf

REPO = "unsloth/Tiny-GGUF"
VARIANT = "UD-Q4_K_XL"
MAIN = f"Tiny-{VARIANT}.gguf"
COMMIT = "a" * 40


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(
        hf_cache_settings, "get_hf_cache_paths", lambda: SimpleNamespace(hub_cache = root)
    )
    monkeypatch.setattr(lc, "_hf_offline_if_unreachable", nullcontext)
    monkeypatch.setattr(gguf_variants, "_VARIANT_REQUIREMENT_LAST_KNOWN", OrderedDict())
    monkeypatch.setattr(gguf_variants, "_VARIANT_REQUIREMENT_FORGOTTEN", False)
    snapshot = root / f"models--{REPO.replace('/', '--')}" / "snapshots" / COMMIT
    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir(parents = True)
    refs = snapshot.parent.parent / "refs"
    refs.mkdir()
    (refs / "main").write_text(COMMIT)

    def download(*names, skip = ()):
        expected = []
        for index, name in enumerate(names):
            kind = "dflash" if name.startswith("dflash-") else "llama"
            source = _write_gguf(tmp_path / "source.gguf", kind).read_bytes()
            data = source + bytes([index]) * (32 if index else 256)
            digest = hashlib.sha256(data).hexdigest()
            if name in skip:
                continue
            (blobs / digest).write_bytes(data)
            link = snapshot / name
            link.parent.mkdir(parents = True, exist_ok = True)
            link.symlink_to(blobs / digest)
            expected.append(ExpectedFile(name, len(data), digest))
        assert write_manifest(
            "model",
            REPO,
            VARIANT,
            expected,
            hub_cache = root,
            commit_hash = COMMIT,
            metadata_derived = True,
        )
        return snapshot

    return download


@pytest.fixture
def backend(tmp_path):
    backend, _ = _backend(tmp_path, vulkan = False, memory = [(0, 24_000, 24_000)])
    backend._remote_non_chat_gguf_refusal = lambda **_k: None
    backend._non_chat_gguf_refusal_for_path = lambda *_a, **_k: None
    probe = backend.probe_server_capabilities
    backend.probe_server_capabilities = lambda binary = None: {
        **probe(binary),
        "mtp_token": "draft-mtp",
        "supports_dspark": True,
        "supports_dflash": True,
        "supports_ple": True,
    }
    return backend


def _hub_lists(monkeypatch, *names):
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: list(names))


def _load(backend, monkeypatch, **settings):
    # _launch always names a path; a Hub load names only the repo.
    load = backend.load_model
    backend.load_model = lambda intent: load(lc.replace(intent, gguf_path = None))
    return _launch(
        backend,
        "",
        REPO,
        hf_repo = REPO,
        hf_variant = VARIANT,
        **settings,
    )["cmd"]


@pytest.mark.parametrize("kind", ["mtp", "dspark", "dflash"])
def test_a_cached_reload_keeps_its_drafter(cache, backend, monkeypatch, kind):
    sidecar = f"{kind}-Tiny.gguf"
    snapshot = cache(MAIN, sidecar)
    _hub_lists(monkeypatch, MAIN, sidecar)
    monkeypatch.setattr(
        "utils.models.gguf_metadata.mtp_drafter_loads_standalone", lambda path: True
    )
    cmd = _load(backend, monkeypatch, speculative_type = kind)
    assert cmd[cmd.index("-m") + 1] == str(snapshot / MAIN)
    assert cmd[cmd.index("--model-draft") + 1] == str(snapshot / sidecar)
    assert backend.hf_repo == REPO


def test_a_cached_vision_quant_loads_while_the_hub_is_unreachable(cache, backend, monkeypatch):
    snapshot = cache(MAIN, "mmproj-BF16.gguf")

    def unreachable(*_a, **_k):
        raise ConnectionError("hub unreachable")

    for name in ("list_repo_files", "model_info", "get_paths_info"):
        monkeypatch.setattr(huggingface_hub, name, unreachable)
    backend._resolve_launch_mmproj_path = lambda *, mmproj_path = None, **_k: mmproj_path
    config = ModelConfig.from_identifier(
        REPO, gguf_variant = VARIANT, owner_session = True, require_llama_server = False
    )
    assert config.is_vision and config.gguf_hf_repo == REPO
    cmd = _load(
        backend,
        monkeypatch,
        is_vision = True,
        speculative_type = "off",
        verified_gguf = config.gguf_verified,
    )
    assert cmd[cmd.index("-m") + 1] == str(snapshot / MAIN)
    assert cmd[cmd.index("--mmproj") + 1] == str(snapshot / "mmproj-BF16.gguf")


def test_a_cached_quant_still_fetches_a_drafter_it_lacks(cache, backend, monkeypatch, tmp_path):
    cache(MAIN)
    _hub_lists(monkeypatch, MAIN, "dspark-Tiny.gguf")
    fetched = _write_gguf(tmp_path / "dspark-Tiny.gguf")
    asked = []
    monkeypatch.setattr(
        lc,
        "hf_hub_download_with_xet_fallback",
        lambda repo, name, *a, **k: asked.append(name) or str(fetched),
    )
    config = ModelConfig.from_identifier(
        REPO, gguf_variant = VARIANT, owner_session = True, require_llama_server = False
    )
    assert (config.gguf_hf_repo, config.gguf_file) == (REPO, None)
    assert config.gguf_verified[2].endswith(MAIN)
    cmd = _load(backend, monkeypatch, speculative_type = "dspark")
    assert asked == ["dspark-Tiny.gguf"]
    assert cmd[cmd.index("--model-draft") + 1] == str(fetched)


def test_a_replaced_engram_shard_is_not_checked(cache, backend, monkeypatch):
    shards = [f"Tiny-{VARIANT}-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    table = "engram/Tiny-engram-Q8_0.gguf_file"
    snapshot = cache(*shards, table, skip = shards[2:])
    monkeypatch.setattr(
        lc,
        "_resolve_engram_swap",
        lambda *a, **k: lc.EngramSwap(EngramTable("Q8_0", table, 1), shards[2]),
    )
    monkeypatch.setattr(lc, "_engram_table_unfetchable_reason", lambda *a: None)
    backend._download_gguf = lambda **k: str(snapshot / shards[0])
    backend._download_engram_table = lambda **k: str(snapshot / table)
    cmd = _load(backend, monkeypatch, engram_precision = "Q8_0", speculative_type = "off")
    assert cmd[cmd.index("--ple") + 1] == str(snapshot / table)

    blob = (snapshot / table).resolve()
    blob.write_bytes(blob.read_bytes()[:-1] + b"\xff")
    with pytest.raises(RuntimeError, match = "engram-Q8_0.gguf_file failed verification"):
        backend.load_model(
            GgufLoadIntent(
                REPO,
                hf_repo = REPO,
                hf_variant = VARIANT,
                engram_precision = "Q8_0",
                speculative_type = "off",
                force_reload = True,
            )
        )


def test_only_the_load_reads_the_whole_file_and_it_can_be_cancelled(cache, backend, monkeypatch):
    cache(MAIN)
    _hub_lists(monkeypatch, MAIN)
    monkeypatch.setattr(lc, "_VERIFIED_BLOBS", OrderedDict())
    config = ModelConfig.from_identifier(
        REPO, gguf_variant = VARIANT, owner_session = True, require_llama_server = False
    )
    assert config.gguf_verified and not lc._VERIFIED_BLOBS
    cancel = threading.Event()
    cancel.set()
    intent = GgufLoadIntent(REPO, hf_repo = REPO, hf_variant = VARIANT, speculative_type = "off")
    with pytest.raises(lc.GgufDownloadCancelled):
        backend.load_model(intent, load_cancel_event = cancel)
    assert not lc._VERIFIED_BLOBS
    _load(backend, monkeypatch, speculative_type = "off")
    assert len(lc._VERIFIED_BLOBS) == 1


def test_only_the_projector_the_load_picks_is_checked(cache, monkeypatch):
    snapshot = cache(MAIN, "mmproj-BF16.gguf")
    blob = (snapshot / "mmproj-BF16.gguf").resolve()
    blob.write_bytes(blob.read_bytes()[:-1] + b"\xff")
    intent = GgufLoadIntent(REPO, hf_repo = REPO, hf_variant = VARIANT, is_vision = True)
    assert lc._local_quant(intent).verified_gguf[2].endswith(MAIN)
    assert lc._local_quant(lc.replace(intent, extra_args = ["--mmproj", "/own.gguf"])) is None
    with pytest.raises(lc.DamagedModelFile):
        lc._verify_launch_cache(
            str(snapshot / MAIN), str(snapshot / "mmproj-BF16.gguf"), REPO, VARIANT
        )


def test_an_unload_stops_the_file_check(cache, backend, monkeypatch):
    cache(MAIN)
    monkeypatch.setattr(lc, "_VERIFIED_BLOBS", OrderedDict())
    real = lc._verified_local_blob

    def unload_meanwhile(*args):
        backend._unload_epoch += 1
        backend._cancel_event.set()
        return real(*args)

    monkeypatch.setattr(lc, "_verified_local_blob", unload_meanwhile)
    intent = GgufLoadIntent(REPO, hf_repo = REPO, hf_variant = VARIANT, speculative_type = "off")
    with pytest.raises(lc.GgufDownloadCancelled):
        backend.load_model(intent)
    assert not lc._VERIFIED_BLOBS


def test_a_damaged_file_is_not_taken_for_a_failed_tensor_split(monkeypatch):
    monkeypatch.setattr(lc.LlamaCppBackend, "_auto_tensor_split_failed", set())
    calls = []

    def load(
        self,
        _intent,
        load_cancel_event = None,
    ):
        calls.append(1)
        self._auto_tensor_launch_key = ("binary", "model", "binary", "model")
        raise lc.DamagedModelFile("failed verification")

    backend = SimpleNamespace(_cancel_event = threading.Event())
    with pytest.raises(lc.DamagedModelFile):
        lc._retry_failed_auto_tensor_split(load)(backend, GgufLoadIntent(REPO))
    assert calls == [1]
    assert not lc.LlamaCppBackend._auto_tensor_split_failed
