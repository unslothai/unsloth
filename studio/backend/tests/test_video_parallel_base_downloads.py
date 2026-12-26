# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""VideoBackend._predownload_base fetches a few files at a time; UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS=1 is the serial loop."""

from __future__ import annotations

import threading
import time
import types

import pytest

from core.inference import video as video_mod
from core.inference.video_families import VIDEO_CANCELLED_MSG

_NAMES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
)


def _sib(name, size):
    return types.SimpleNamespace(rfilename = name, size = size, lfs = None, blob_id = None)


class _Api:
    def __init__(self, token = None):
        pass

    def model_info(
        self,
        repo,
        files_metadata = True,
        **_kw,
    ):
        return types.SimpleNamespace(
            sha = "0" * 40, siblings = [_sib(n, i + 1) for i, n in enumerate(_NAMES)]
        )


@pytest.fixture
def hub(monkeypatch, tmp_path):
    import huggingface_hub
    import huggingface_hub.constants as hub_constants

    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "other"))
    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    state = {"inflight": 0, "peak": 0, "names": [], "fail": None, "events": []}
    lock = threading.Lock()
    snap = tmp_path / "snap"

    def _download(
        repo,
        name,
        token,
        revision = None,
        cancel_event = None,
        **_kw,
    ):
        with lock:
            state["inflight"] += 1
            state["peak"] = max(state["peak"], state["inflight"])
            state["names"].append(name)
            state["events"].append(cancel_event)
        try:
            time.sleep(0.05)
            if state["fail"] == name:
                raise OSError(f"network error on {name}")
            path = snap / name
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b"x")
            return str(path)
        finally:
            with lock:
                state["inflight"] -= 1

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", _download)
    state["snap"] = snap
    return state


def _pull(backend):
    return backend._predownload_base(
        "Lightricks/LTX-2", None, "pipeline", fetch_repo = "unsloth/LTX-2-FP8", revision = "c" * 40
    )


def test_inline_video_reuses_only_matching_plain_files(tmp_path, monkeypatch):
    import hashlib
    from huggingface_hub import constants
    from hub.utils.snapshot_reuse import repo_cache_dir

    base = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    repo = "unsloth/Wan2.2-TI2V-5B-FP8"
    old, new = "a" * 40, "b" * 40
    monkeypatch.delenv("UNSLOTH_VIDEO_REUSE_SNAPSHOT", raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("hub.utils.snapshot_reuse._digest_cache_path", lambda: None)
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr("huggingface_hub.file_download.are_symlinks_supported", lambda root: False)
    monkeypatch.setattr(
        video_mod,
        "resolve_diffusion_device_target",
        lambda **kw: types.SimpleNamespace(device = "cpu"),
    )
    cache = repo_cache_dir("model", repo)
    (cache / "refs").mkdir(parents = True)
    (cache / "refs/main").write_text(old)
    dest = cache / "snapshots" / new
    siblings = []
    changed = "vae/config.json"
    unknown = "transformer/config.json"
    for name in _NAMES:
        path = cache / "snapshots" / old / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"old")
        sibling = _sib(name, 3)
        if name != unknown:
            data = b"new" if name == changed else b"old"
            sibling.lfs = {"sha256": hashlib.sha256(data).hexdigest()}
        siblings.append(sibling)

    def info(self, repo_id, **kw):
        assert repo_id == repo
        return types.SimpleNamespace(sha = new, siblings = siblings)

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", info)
    misses = []

    def fetch(repo_id, name, token, **kw):
        assert repo_id == repo and kw["revision"] == new
        path = dest / name
        if not path.is_file():
            misses.append(name)
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b"new" if name == changed else b"old")
        return str(path)

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    backend = video_mod.VideoBackend()
    loaded = {}
    monkeypatch.setattr(backend, "load_pipeline", lambda **kw: loaded.update(kw))
    backend._run_load(
        repo_id = base,
        model_kind = "pipeline",
        text_encoder_quant = "none",
        transformer_quant = "none",
        _load_token = backend._load_token,
    )
    assert loaded["_base_local_dir"] == str(dest)
    assert sorted(misses) == [unknown, changed]
    assert (dest / changed).read_bytes() == b"new"
    assert (dest / "model_index.json").read_bytes() == b"old"
    assert (cache / "refs/main").read_text() == old


@pytest.mark.parametrize("disabled", [False, True])
def test_inline_wan_pair_reuses_pinned_experts_and_companions(tmp_path, monkeypatch, disabled):
    import hashlib
    from huggingface_hub import constants
    from hub.utils.snapshot_reuse import repo_cache_dir

    repo = "Comfy-Org/Wan-2.2"
    base = "unsloth/Wan2.2-T2V-A14B-FP8"
    high = "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors"
    low = high.replace("high_noise", "low_noise")
    vae = "vae/diffusion_pytorch_model.safetensors"
    encoder = "text_encoder/model.safetensors"
    old = "a" * 40
    revisions = {repo: "b" * 40, base: "c" * 40}
    files = {repo: [high, low], base: ["model_index.json", vae, encoder]}
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    monkeypatch.delenv("UNSLOTH_VIDEO_REUSE_SNAPSHOT", raising = False)
    if disabled:
        monkeypatch.setenv("UNSLOTH_VIDEO_REUSE_SNAPSHOT", "0")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("hub.utils.snapshot_reuse._digest_cache_path", lambda: None)
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr("huggingface_hub.file_download.are_symlinks_supported", lambda root: False)
    monkeypatch.setattr(
        video_mod,
        "resolve_diffusion_device_target",
        lambda **kw: types.SimpleNamespace(device = "cpu"),
    )
    listings = {}
    for source, names in files.items():
        cache = repo_cache_dir("model", source)
        (cache / "refs").mkdir(parents = True)
        (cache / "refs/main").write_text(old)
        siblings = []
        for name in names:
            path = cache / "snapshots" / old / name
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b"old")
            sibling = _sib(name, 3)
            # Same size, different content for one expert.
            sibling.lfs = {"sha256": hashlib.sha256(b"new" if name == low else b"old").hexdigest()}
            siblings.append(sibling)
        listings[source] = types.SimpleNamespace(sha = revisions[source], siblings = siblings)

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", lambda self, repo, **kw: listings[repo])
    misses = []

    def fetch(source, name, token, **kw):
        assert kw["revision"] == revisions[source]
        path = repo_cache_dir("model", source) / "snapshots" / kw["revision"] / name
        if not path.is_file():
            misses.append(name)
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b"new" if name == low else b"old")
        return str(path)

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    backend = video_mod.VideoBackend()
    loaded = {}
    monkeypatch.setattr(backend, "load_pipeline", lambda **kw: loaded.update(kw))
    pick = dict(gguf_filename = high, model_kind = "single_file", text_encoder_quant = "none")
    plan = backend.download_plan(repo, **pick)
    assert plan["entries"] == [] and plan["required_bytes"] == 15
    backend._run_load(repo_id = repo, _load_token = backend._load_token, **pick)
    assert loaded["_checkpoint_fetch"] == (repo, revisions[repo])
    assert loaded["_base_fetch_revision"] == revisions[base]
    assert sorted(misses) == (sorted(files[repo] + files[base]) if disabled else [low])
    for source, names in files.items():
        cache = repo_cache_dir("model", source)
        assert (cache / "refs/main").read_text() == old
        for name in names:
            path = cache / "snapshots" / revisions[source] / name
            assert path.read_bytes() == (b"new" if name == low else b"old")


def test_base_files_download_a_few_at_a_time(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "3")
    root = _pull(video_mod.VideoBackend())
    assert hub["peak"] >= 2, f"base files were fetched one by one (peak in flight {hub['peak']})"
    assert hub["peak"] <= 3
    assert root == str(hub["snap"])
    assert sorted(hub["names"]) == sorted(_NAMES)


def test_one_worker_keeps_the_serial_loop(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    root = _pull(video_mod.VideoBackend())
    assert hub["peak"] == 1
    assert root == str(hub["snap"])
    assert hub["names"] == list(_NAMES)


def test_a_failed_file_still_falls_back_to_from_pretrained(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "3")
    hub["fail"] = "vae/diffusion_pytorch_model.safetensors"
    assert _pull(video_mod.VideoBackend()) is None


def test_a_cancelled_load_still_raises_and_fetches_nothing(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "3")
    backend = video_mod.VideoBackend()
    backend._cancel_event.set()
    with pytest.raises(RuntimeError, match = VIDEO_CANCELLED_MSG):
        _pull(backend)
    assert hub["names"] == []


def test_a_cancel_mid_pull_reaches_running_downloads(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "2")
    backend = video_mod.VideoBackend()
    seen = threading.Event()
    real = video_mod.VideoBackend._predownload_base

    def _cancel_soon():
        seen.wait(2.0)
        backend._cancel_event.set()

    import utils.hf_xet_fallback as xet

    inner = xet.hf_hub_download_with_xet_fallback

    def _slow(
        repo,
        name,
        token,
        cancel_event = None,
        **kw,
    ):
        seen.set()
        # A real download aborts when its event is set; wait for it like one.
        if cancel_event is not None and cancel_event.wait(2.0):
            raise RuntimeError("download stopped")
        return inner(repo, name, token, cancel_event = cancel_event, **kw)

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _slow)
    threading.Thread(target = _cancel_soon, daemon = True).start()
    start = time.monotonic()
    with pytest.raises(RuntimeError, match = VIDEO_CANCELLED_MSG):
        real(backend, "Lightricks/LTX-2", None, "pipeline", fetch_repo = "unsloth/LTX-2-FP8")
    assert time.monotonic() - start < 2.0
