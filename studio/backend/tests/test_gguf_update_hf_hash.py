# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import os
from collections import OrderedDict
from types import SimpleNamespace

import httpx
import pytest
from huggingface_hub import HfApi
from huggingface_hub.errors import OfflineModeIsEnabled

from hub.services.models import gguf_variants as GV
from hub.utils import inventory_scan
from hub.utils.gguf import GgufVariantInfo
from utils import hf_cache_settings, hub_settings
from .gguf_cache_location_fixtures import cache_locations

NAME = "Model-UD-Q4_K_XL.gguf"
ENDPOINT = "https://hf-mirror.example"
OLD, NEW = "a" * 64, "b" * 64


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    hub = SimpleNamespace(endpoint = ENDPOINT, now = 1.0, replies = {}, calls = [])

    def model_info(api, repo_id, **kwargs):
        hub.calls.append((repo_id, api.endpoint, api.token, kwargs))
        reply = hub.replies.pop(repo_id, ())
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(siblings = reply)

    monkeypatch.setattr(HfApi, "model_info", model_info)
    monkeypatch.setenv(hub_settings.SOURCE_ENV, hub_settings.MODELSCOPE)
    monkeypatch.setattr(hub_settings, "hugging_face_endpoint", lambda: hub.endpoint)
    monkeypatch.setattr(GV, "time", SimpleNamespace(monotonic = lambda: hub.now))
    monkeypatch.setattr(GV, "_HF_UPDATE_COOLDOWNS", {})
    monkeypatch.setattr(GV, "_HF_UPSTREAM_SIBLINGS", OrderedDict())
    monkeypatch.setattr(GV, "_VARIANT_REQUIREMENT_CACHE", OrderedDict())
    monkeypatch.setattr(GV, "_VARIANT_REQUIREMENT_LAST_KNOWN", OrderedDict())
    return hub


def _sibling(name, sha, size):
    return SimpleNamespace(rfilename = name, size = size, lfs = {"sha256": sha})


def test_source_gate_and_anonymous_positive_cache(hub, monkeypatch):
    monkeypatch.setenv(hub_settings.SOURCE_ENV, hub_settings.HUGGINGFACE)
    assert GV._hf_update_requirements("org/repo") is None

    monkeypatch.setenv(hub_settings.SOURCE_ENV, hub_settings.MODELSCOPE)
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    assert GV._hf_update_requirements("org/repo") == {}
    assert not hub.calls
    monkeypatch.delenv("TRANSFORMERS_OFFLINE")
    hub.replies["org/repo"] = [_sibling(NAME, NEW, 256)]
    found = GV._hf_update_requirements("org/repo")
    assert found["ud-q4_k_xl"].main_hashes == {NEW}
    assert GV._hf_update_requirements("ORG/repo") == found
    assert hub.calls == [("org/repo", ENDPOINT, False, {"files_metadata": True, "timeout": 3.0})]
    hub.endpoint = "https://other-hf-mirror.example"
    hub.replies["org/repo"] = [_sibling(NAME, OLD, 256)]
    assert GV._hf_update_requirements("org/repo")["ud-q4_k_xl"].main_hashes == {OLD}


def test_private_lookup_expires_and_transient_offline_retries_immediately(hub):
    denied = httpx.Response(404, request = httpx.Request("GET", ENDPOINT))
    hub.replies["org/private"] = httpx.HTTPStatusError(
        "private", request = denied.request, response = denied
    )
    assert GV._hf_update_requirements("org/private") == {}
    hub.now += 119
    assert GV._hf_update_requirements("org/private") == {}
    GV._hf_update_requirements("org/other")
    hub.now += 2
    hub.replies["org/private"] = [_sibling(NAME, NEW, 256)]
    assert set(GV._hf_update_requirements("org/private")) == {"ud-q4_k_xl"}
    assert [call[0] for call in hub.calls] == ["org/private", "org/other", "org/private"]
    hub.replies["org/loading"] = OfflineModeIsEnabled("local load")
    assert GV._hf_update_requirements("org/loading") == {}
    hub.replies["org/loading"] = [_sibling(NAME, NEW, 256)]
    assert set(GV._hf_update_requirements("org/loading")) == {"ud-q4_k_xl"}


@pytest.mark.parametrize("flavour", ["httpx", "httpx2"])
@pytest.mark.parametrize("error", ["ConnectTimeout", "ProxyError", "ReadError"])
def test_connection_cooldown_is_per_endpoint_and_expires(hub, monkeypatch, flavour, error):
    # ProxyError / ReadError reach only the update check's own TransportError test, not connection_failed.
    transport_error = getattr(pytest.importorskip(flavour), error)
    newer = "https://other-hf-mirror.example"
    hub.replies.update({repo: transport_error("offline") for repo in ("org/old", "org/new")})
    lookup = HfApi.model_info

    def model_info(api, repo_id, **kwargs):
        if api.endpoint == ENDPOINT:
            hub.endpoint = newer
            late_error = hub.replies[repo_id]
            hub.replies[repo_id] = [_sibling(NAME, NEW, 256)]
            GV._hf_update_requirements(repo_id)
            GV._hf_update_requirements("org/new")
            hub.replies[repo_id] = late_error
        return lookup(api, repo_id, **kwargs)

    monkeypatch.setattr(HfApi, "model_info", model_info)
    assert GV._hf_update_requirements("org/old") == {}
    assert set(GV._hf_update_requirements("org/old")) == {"ud-q4_k_xl"}
    hub.now += 119
    assert GV._hf_update_requirements("org/skipped") == {}
    hub.endpoint = "https://third-hf-mirror.example"
    GV._hf_update_requirements("org/fresh")
    hub.endpoint = newer
    hub.now += 2
    GV._hf_update_requirements("org/retry")
    assert [call[0] for call in hub.calls] == [
        "org/old",
        "org/new",
        "org/old",
        "org/fresh",
        "org/retry",
    ]


@pytest.mark.parametrize(
    "scenario",
    [
        "mirror-update",
        "other-projector",
        "upstream-update",
        "repo-alias",
        "hf-source",
        "upstream-only-not-ready",
        "cache-preferred",
        "offline",
    ],
)
def test_listing_update_badge(hub, cache_locations, monkeypatch, scenario):
    repo_id, paths = cache_locations
    active_cache = hf_cache_settings.get_hf_cache_paths().hub_cache
    quant, (repo, path) = next(
        (q, source) for q, source in paths.items() if source[0].parent == active_cache
    )
    repo_alias = scenario == "repo-alias"
    if repo_alias or scenario == "upstream-update":
        repo_id = "unslothai/Qwen3-ASR-0.6B-GGUF" if repo_alias else "zai-org/Model-GGUF"
        relative_path = path.relative_to(repo)
        repo = repo.rename(active_cache / ("models--" + repo_id.replace("/", "--")))
        path = repo / relative_path
    payload = b"GGUF" + path.read_bytes()[4:]
    blob = repo / "blobs" / OLD
    blob.parent.mkdir(exist_ok = True)
    blob.write_bytes(payload)
    path.unlink()
    path.symlink_to(os.path.relpath(blob, path.parent))

    size = len(payload)
    mirror_changed = scenario in {"mirror-update", "hf-source"}
    upstream_only = scenario == "upstream-only-not-ready"
    mirror_size = size + 128 if mirror_changed or upstream_only else size
    mirror = [_sibling(path.name, NEW if mirror_changed else OLD, mirror_size)]
    remote = [_sibling(path.name, NEW, size)]
    if scenario == "other-projector":
        mmproj = repo / "blobs" / ("c" * 64)
        mmproj.write_bytes(payload)
        (path.parent / "mmproj-F16.gguf").symlink_to(os.path.relpath(mmproj, path.parent))
        mirror.append(_sibling("mmproj-F16.gguf", mmproj.name, size))
        remote = [_sibling(path.name, OLD, size), _sibling("mmproj-BF16.gguf", "d" * 64, size)]
    if scenario == "hf-source":
        monkeypatch.setenv(hub_settings.SOURCE_ENV, hub_settings.HUGGINGFACE)
    hub.replies[repo_id] = (
        httpx.ConnectTimeout("offline") if scenario == "mirror-update" else remote
    )
    variant = GgufVariantInfo(filename = path.name, quant = quant, size_bytes = mirror_size)
    mirror_calls = []

    def list_mirror(*args, **kwargs):
        mirror_calls.append(repo_id)
        return [variant], len(mirror) > 1, mirror

    prefer_local_cache = scenario == "cache-preferred"
    offline = scenario == "offline"
    if prefer_local_cache:
        monkeypatch.setattr(GV, "select_gguf_cache_snapshot", lambda *a, **kw: None)
    monkeypatch.setattr(GV, "list_gguf_variants", list_mirror)
    inventory_scan.invalidate_hf_cache_scans()

    result = asyncio.run(
        GV.get_gguf_variants_response(
            repo_id,
            prefer_local_cache = prefer_local_cache,
            offline = offline,
            local_path = str(path.parent) if repo_alias else None,
        )
    )
    row = next(v for v in result.variants if v.quant == quant)
    assert row.downloaded is not upstream_only
    assert row.update_available is (mirror_changed or scenario == "upstream-update")
    assert bool(mirror_calls) is not offline
    assert len(hub.calls) == (
        0 if prefer_local_cache or offline or repo_alias or scenario == "hf-source" else 1
    )
