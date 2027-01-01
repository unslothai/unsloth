# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_common_store_room import _blobs, _fetched, stored  # noqa: E402, F401
from test_shared_files import (  # noqa: E402, F401
    _BACKEND_DIR,
    A,
    B,
    ENCODER,
    FILES,
    VAE,
    _download,
    _sha,
    hub,
)

from hub.utils import shared_files  # noqa: E402
from hub.utils.download_manifest import ExpectedFile  # noqa: E402

SIZE = sum(map(len, FILES[B].values()))
SHARED = len(ENCODER) + len(VAE)


@pytest.fixture
def window(tmp_path, hub, stored, monkeypatch):  # noqa: F811
    from huggingface_hub import constants
    from hub.utils import state_dir
    from utils import hf_cache_settings

    monkeypatch.setattr(constants, "ENDPOINT", hub.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(stored))
    monkeypatch.setattr(shared_files, "_hub_files", {})
    monkeypatch.setattr(shared_files, "_WINDOW_WAIT_SECONDS", 60)
    state = tmp_path / "window-state"
    state.mkdir()
    monkeypatch.setattr(state_dir, "state_root", lambda create = False: state)
    return {
        "entries": [{"repo_id": B, "files": list(FILES[B]), "bytes": SIZE, "checkpoint": True}],
        "total_bytes": SIZE,
    }


@pytest.mark.parametrize("xet", [True, False])
def test_the_window_names_what_the_download_fetches(tmp_path, hub, window, xet):  # noqa: F811
    plan = shared_files.less_shared_files(window)
    whole = shared_files.shared_repo_bytes(B)
    files = [ExpectedFile(name, len(data), _sha(data)) for name, data in FILES[B].items()]
    each = shared_files.shared_expected_files(B, files)
    _download(tmp_path, hub, B, symlinks = "yes", xet = xet)
    fetched = _fetched(hub)
    assert fetched == SIZE - SHARED
    assert plan["total_bytes"] == plan["entries"][0]["bytes"] == fetched
    assert plan["entries"][0]["shared_bytes"] == SHARED
    assert whole == (SHARED, fetched)
    assert each == {"te/encoder.safetensors": len(ENCODER), "vae/vae.safetensors": len(VAE)}
    # Now the model has them itself, and a plan leaves those out before.
    assert shared_files.less_shared_files(window) == window


@pytest.mark.parametrize("why", ["turned off", "size", "no xet", "other content", "offline"])
def test_the_full_size_when_the_file_will_be_fetched(hub, window, stored, monkeypatch, why):  # noqa: F811
    from huggingface_hub import constants

    if why == "turned off":
        monkeypatch.setattr(constants, "HF_HUB_DISABLE_SHARED_BLOBS", True)
    elif why == "size":
        for path in stored.glob("blobs/??/*"):
            if "." not in path.name:
                path.chmod(0o644)
                path.write_bytes(path.read_bytes()[:-1])
    elif why == "no xet":
        hub.xet.clear()
    elif why == "other content":
        hub.xet.update({sha: "0" * 64 for sha in hub.xet})
    else:
        hub.server.shutdown()
        hub.server.server_close()
    assert shared_files.less_shared_files(window) == window
    assert shared_files.shared_repo_bytes(B) == (0, 0)


def test_without_a_stored_file_the_hub_is_not_asked(hub, window, stored, monkeypatch):  # noqa: F811
    from huggingface_hub import HfApi

    for path in stored.glob("blobs/??/*"):
        path.unlink()
    asked = []
    monkeypatch.setattr(HfApi, "get_paths_info", lambda *a, **_k: asked.append(a) or [])
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **_k: asked.append(a))
    assert shared_files.less_shared_files(window) == window
    assert shared_files.shared_repo_bytes(B) == (0, 0)
    assert not asked


_LOAD = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, sys.argv[1])
    from core.inference import llama_cpp
    from core.inference.engram_tables import EngramTable
    kind, room, repo, *names = sys.argv[2:]
    llama_cpp.download_free_bytes = lambda _path: int(room)
    llama_cpp._resolve_variant_gguf_files = lambda *_args: (names[0], names[1:])
    if kind == "stopped":
        def stopped(*_args, **_kwargs):
            raise RuntimeError("Cancelled")
        llama_cpp.hf_hub_download_with_xet_fallback = stopped
    backend = llama_cpp.LlamaCppBackend()
    if names[1:]:
        path = backend._download_gguf(
            hf_repo = repo, hf_variant = "Q4_K_M", allow_smaller_fallback = False)
    else:
        path = backend._download_engram_table(
            hf_repo = repo, table = EngramTable("Q8_0", names[0], int(room) + 1))
    print("LOADED", path)
    """
)
SHARDS = ["m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf"]
TABLE = ["engram/m-engram-Q8_0.gguf_file"]
NEW_SHARD = FILES[B]["transformer.safetensors"]


def _load(
    tmp_path,
    hub,
    stored,
    names,
    room,
    kind = "load",
):  # noqa: F811
    hub.files[B] = dict(zip(names, [ENCODER, NEW_SHARD]))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING", "UNSLOTH_"))}
    env.update(
        HF_ENDPOINT = hub.url,
        HF_HOME = str(tmp_path / "home"),
        HF_HUB_CACHE = str(stored),
        HF_HUB_DISABLE_XET = "1",
        HF_HUB_DISABLE_TELEMETRY = "1",
        UNSLOTH_STUDIO_HOME = str(tmp_path / "studio"),
        NO_PROXY = "127.0.0.1",
    )
    return subprocess.run(
        [sys.executable, "-c", _LOAD, str(_BACKEND_DIR), kind, str(room), B, *names],
        env = env,
        capture_output = True,
        text = True,
        timeout = 300,
    )


@pytest.mark.parametrize("fits", [True, False])
def test_the_load_of_a_gguf_that_fits_is_not_refused(tmp_path, hub, stored, fits):  # noqa: F811
    done = _load(tmp_path, hub, stored, SHARDS, len(NEW_SHARD) + (1000 if fits else -1))
    if fits:
        assert done.returncode == 0, done.stderr[-3000:]
        loaded = Path(done.stdout.split("LOADED", 1)[1].strip())
        assert loaded.read_bytes() == ENCODER
        assert (loaded.parent / SHARDS[1]).read_bytes() == NEW_SHARD
        assert _fetched(hub) == len(NEW_SHARD)
    else:
        assert "Not enough disk space" in done.stderr
        assert _fetched(hub) == 0 and not _blobs(stored)


@pytest.mark.parametrize("names", [SHARDS, TABLE])
def test_a_stopped_load_takes_its_links_back(tmp_path, hub, stored, names):  # noqa: F811
    room = len(NEW_SHARD) + 1000 if names is SHARDS else len(ENCODER) - 1
    done = _load(tmp_path, hub, stored, names, room, kind = "stopped")
    assert "GgufDownloadCancelled" in done.stderr, done.stderr[-3000:]
    assert not _blobs(stored)


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("names", [SHARDS, TABLE])
def test_a_link_without_a_snapshot_needs_no_room(tmp_path, hub, stored, names, left):  # noqa: F811
    if left:
        blob = stored / "models--Org--Family-Base" / "blobs" / _sha(ENCODER)
        blob.parent.mkdir(parents = True)
        kept = stored / "models--Org--Family-Turbo" / "blobs" / _sha(ENCODER)
        blob.symlink_to(os.readlink(kept))
    room = len(NEW_SHARD) + 1000 if names is SHARDS else len(ENCODER) - 1
    done = _load(tmp_path, hub, stored, names, room)
    assert done.returncode == 0, done.stderr[-3000:]
    assert Path(done.stdout.split("LOADED", 1)[1].strip()).read_bytes() == ENCODER
    assert _fetched(hub) == (len(NEW_SHARD) if names is SHARDS else 0)


def test_an_api_download_that_fits_is_not_refused(window, monkeypatch):
    from core.inference import openai_auto_download as auto
    from hub.utils import download_registry

    files = [ExpectedFile(name, len(data), _sha(data)) for name, data in FILES[B].items()]
    plan = SimpleNamespace(expected_files = tuple(files))
    linked = auto._shared_files(B, plan, None)
    assert sum(linked.values()) == SHARED
    assert auto._shared_files(B, None, None) == {}
    partial = {_sha(ENCODER): 500, _sha(NEW_SHARD): 300}
    monkeypatch.setattr(
        download_registry,
        "existing_blob_bytes",
        lambda _type, _repo, hashes: sum(partial.get(sha, 0) for sha in hashes),
    )
    assert auto._remaining_bytes(B, plan, SIZE) == SIZE - 800
    assert auto._remaining_bytes(B, plan, SIZE, linked) == SIZE - SHARED - 300
