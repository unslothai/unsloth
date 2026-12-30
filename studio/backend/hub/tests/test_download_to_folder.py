# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Download to: a model download aimed at a chosen folder instead of the Models folder (#10872)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from hub.services.models import downloads
from hub.services.models import local_inventory
from utils import hf_cache_settings


@pytest.fixture()
def settings_store(monkeypatch, tmp_path):
    store = {}
    monkeypatch.setattr(hf_cache_settings, "_EXPLICIT_CACHE_ENV", {})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    # macOS tmp_path sits under /private/var, which the system-folder guard refuses.
    monkeypatch.setattr("hub.storage.scan_folders.is_denied_system_path", lambda _path: False)
    monkeypatch.setattr(
        "storage.studio_db.get_app_setting",
        lambda key, fallback = None: store.get(key, fallback),
    )
    monkeypatch.setattr(
        "storage.studio_db.upsert_app_settings",
        lambda values: store.update(values) or values,
    )
    return store


def test_no_download_dir_is_the_models_folder(settings_store):
    active = hf_cache_settings.get_hf_cache_paths()
    assert hf_cache_settings.download_cache_paths(None) == active
    assert hf_cache_settings.download_cache_paths("  ") == active


def test_download_dir_is_laid_out_like_a_models_folder(settings_store, tmp_path):
    target = tmp_path / "drive-e" / "models"
    target.parent.mkdir()

    paths = hf_cache_settings.download_cache_paths(str(target))

    assert paths.cache_home == target.resolve()
    assert paths.hub_cache == target.resolve() / "hub"
    assert paths.xet_cache == target.resolve() / "xet"
    assert (target / "hub").is_dir()
    assert hf_cache_settings.get_hf_cache_paths().source == "default"


def test_download_dir_equal_to_models_folder_is_the_default(settings_store, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    hf_cache_settings.set_hf_cache_home(str(models))

    assert hf_cache_settings.download_cache_paths(str(models)) == (
        hf_cache_settings.get_hf_cache_paths()
    )


def test_download_dir_is_validated_like_the_models_folder(settings_store, tmp_path):
    with pytest.raises(ValueError, match = "absolute"):
        hf_cache_settings.download_cache_paths("relative/models")
    with pytest.raises(ValueError, match = "parent folder"):
        hf_cache_settings.download_cache_paths(str(tmp_path / "missing" / "models"))


def test_remember_cache_home_is_idempotent_and_scanned(settings_store, tmp_path):
    target = tmp_path / "drive-d"
    target.mkdir()

    hf_cache_settings.remember_cache_home(target)
    hf_cache_settings.remember_cache_home(target)

    assert settings_store[hf_cache_settings.DOWNLOAD_HOMES_SETTING_KEY] == [str(target.resolve())]
    assert target.resolve() / "hub" in hf_cache_settings.known_hf_hub_caches()


def test_download_folder_is_known_even_with_a_full_models_folder_history(settings_store, tmp_path):
    full = [str(tmp_path / f"old-{i}") for i in range(hf_cache_settings.MAX_CACHE_HISTORY)]
    settings_store[hf_cache_settings.CACHE_HISTORY_SETTING_KEY] = list(full)
    target = tmp_path / "new"
    target.mkdir()

    hf_cache_settings.remember_cache_home(target)

    assert settings_store[hf_cache_settings.CACHE_HISTORY_SETTING_KEY] == full
    assert target.resolve() / "hub" in hf_cache_settings.known_hf_hub_caches()


def _start(monkeypatch, body):
    calls = {"claim": [], "spawn": [], "scan_folders": [], "repo": []}

    class _Registry:
        def claim(self, key, transport, **kwargs):
            calls["claim"].append(kwargs)
            return True, "running"

        def current_generation(self, _key):
            return 1

        def peer_blob_hashes(self, _key):
            return frozenset()

        def get_job_metadata(self, _key):
            return None

    monkeypatch.setattr(downloads, "_registry", _Registry())
    monkeypatch.setattr(downloads, "resolve_cached_repo_id_case", lambda repo_id, **_k: repo_id)
    monkeypatch.setattr(downloads, "_load_in_flight", lambda _repo_id: False)
    monkeypatch.setattr(
        downloads.download_lifecycle, "largest_download_file_bytes", lambda *a, **k: None
    )
    monkeypatch.setattr(
        downloads.download_lifecycle,
        "resolve_requested_use_xet",
        lambda *a, **k: (False, "test"),
    )
    for name in ("record_download_account", "require_live_account"):
        monkeypatch.setattr(downloads.download_lifecycle, name, lambda *a, **k: None)

    def _launch(_registry, _key, *, spawn, **_kwargs):
        spawn()
        return "running"

    monkeypatch.setattr(downloads.download_lifecycle, "launch_worker", _launch)
    monkeypatch.setattr(
        downloads,
        "_spawn_download_worker",
        lambda *a, **kwargs: calls["repo"].append(a[0])
        or calls["spawn"].append(kwargs["cache_env"]),
    )
    monkeypatch.setattr(
        local_inventory,
        "add_scan_folder_response",
        lambda path, recursive = None: calls["scan_folders"].append(path) or {"path": path},
    )
    result = asyncio.run(downloads.download_model_response(body))
    return result, calls


def _body(**over):
    body = {
        "repo_id": "Org/Model",
        "gguf_variant": None,
        "use_xet": False,
        "scope_id": None,
        "files": None,
        "download_dir": None,
        "engram_precision": None,
    }
    body.update(over)
    return SimpleNamespace(**body)


def test_download_without_download_dir_keeps_the_models_folder(settings_store, monkeypatch):
    active = hf_cache_settings.get_hf_cache_paths()

    result, calls = _start(monkeypatch, _body())

    assert result["accepted"] is True
    assert calls["claim"][0]["hub_cache"] == str(active.hub_cache)
    assert calls["spawn"][0]["HF_HUB_CACHE"] == str(active.hub_cache)
    assert calls["scan_folders"] == []
    assert hf_cache_settings.DOWNLOAD_HOMES_SETTING_KEY not in settings_store


def test_download_to_folder_routes_worker_and_registers_folder(
    settings_store, monkeypatch, tmp_path
):
    target = tmp_path / "drive-e"
    target.mkdir()
    hub = target.resolve() / "hub"

    for _ in range(2):
        result, calls = _start(monkeypatch, _body(download_dir = str(target)))
        assert result["accepted"] is True
        assert calls["claim"][0]["hub_cache"] == str(hub)
        assert calls["claim"][0]["xet_cache"] == str(target.resolve() / "xet")
        assert calls["spawn"][0]["HF_HUB_CACHE"] == str(hub)
        assert calls["scan_folders"] == [str(target.resolve())]

    assert settings_store[hf_cache_settings.DOWNLOAD_HOMES_SETTING_KEY] == [str(target.resolve())]
    assert hub in hf_cache_settings.known_hf_hub_caches()
    assert hf_cache_settings.get_hf_cache_paths().source == "default"


def test_bad_download_dir_is_a_400_and_starts_nothing(settings_store, monkeypatch, tmp_path):
    with pytest.raises(HTTPException) as exc:
        _start(monkeypatch, _body(download_dir = str(tmp_path / "missing" / "models")))
    assert exc.value.status_code == 400


def test_managed_account_cannot_choose_a_download_folder(settings_store, monkeypatch, tmp_path):
    monkeypatch.setattr(downloads.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(downloads.account_access, "account_hf_token", lambda token: token)
    monkeypatch.setattr(downloads.account_access, "authorize_download", lambda *a, **k: None)
    with pytest.raises(HTTPException) as exc:
        downloads._download_cache_paths(str(tmp_path))
    assert exc.value.status_code == 403


@pytest.mark.parametrize("update_models_folder", [False, True])
def test_gguf_update_targets_the_selected_cache_copy(
    settings_store, monkeypatch, tmp_path, update_models_folder
):
    from hub.utils.host_paths import cache_reference

    active = hf_cache_settings.get_hf_cache_paths()
    other = hf_cache_settings.download_cache_paths(str(tmp_path / "other"))
    hf_cache_settings.remember_cache_home(other.cache_home)
    selected, different = (active, other) if update_models_folder else (other, active)
    repo = selected.hub_cache / "models--Org--Model"
    snapshot = repo / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    (snapshot / "old-Q4_K_M-00002-of-00002.gguf").write_bytes(b"old shard")
    unchanged = "b" * 64
    (repo / "blobs").mkdir()
    (repo / "blobs" / unchanged).write_bytes(b"unchanged shard")
    alternate_repo = different.hub_cache / repo.name
    alternate_repo.mkdir(parents = True)

    async def fake_audio_target(repo_id, variant, *_args, **kwargs):
        assert kwargs["hub_cache"] == selected.hub_cache
        return repo_id, variant

    def fake_variant_hashes(
        *_a,
        repo_cache_dir = None,
        **_k,
    ):
        assert repo_cache_dir == selected.hub_cache / repo.name
        return frozenset({unchanged})

    monkeypatch.setattr(downloads, "_audio_cpp_target", fake_audio_target)
    monkeypatch.setattr(downloads.gguf_variants, "gguf_variant_blob_hashes", fake_variant_hashes)
    result, calls = _start(
        monkeypatch,
        _body(
            gguf_variant = "Q4_K_M",
            update_cache_path = cache_reference(str(snapshot)),
            download_dir = str(different.cache_home),
        ),
    )

    assert result["accepted"] is True
    assert calls["claim"][0]["completed_baseline_bytes"] == len(b"unchanged shard")
    assert calls["claim"][0]["hub_cache"] == str(selected.hub_cache)
    assert calls["spawn"][0]["HF_HUB_CACHE"] == str(selected.hub_cache)
    assert calls["scan_folders"] == []
    assert not list(alternate_repo.iterdir())

    def transport_status(_repo, _variant, _token, *, hub_cache):
        assert hub_cache == selected.hub_cache
        return {"has_partial": False, "last_transport": None, "resumable": False}

    monkeypatch.setattr(downloads, "_variant_transport_status", transport_status)
    asyncio.run(
        downloads.get_model_transport_status_response(
            "Org/Model", "Q4_K_M", update_cache_path = cache_reference(str(snapshot))
        )
    )


def test_gguf_update_keeps_the_selected_copy_repo_casing(settings_store, monkeypatch, tmp_path):
    from hub.utils.host_paths import cache_reference

    active = hf_cache_settings.get_hf_cache_paths()
    other = hf_cache_settings.download_cache_paths(str(tmp_path / "other"))
    hf_cache_settings.remember_cache_home(other.cache_home)
    (active.hub_cache / "models--Org--Model").mkdir(parents = True)
    repo = other.hub_cache / "models--org--model"
    snapshot = repo / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    seen = []

    async def fake_audio_target(repo_id, variant, *_args, **_kwargs):
        return repo_id, variant

    def fake_variant_hashes(repo_id, *_a, **_k):
        seen.append(repo_id)
        return frozenset()

    def transport_status(repo_id, _variant, _token, *, hub_cache):
        seen.append(repo_id)
        return {"has_partial": False, "last_transport": None, "resumable": False}

    monkeypatch.setattr(downloads, "_audio_cpp_target", fake_audio_target)
    monkeypatch.setattr(downloads.gguf_variants, "gguf_variant_blob_hashes", fake_variant_hashes)
    monkeypatch.setattr(downloads, "_variant_transport_status", transport_status)
    body = _body(gguf_variant = "Q4_K_M", update_cache_path = cache_reference(str(snapshot)))
    _result, calls = _start(monkeypatch, body)
    asyncio.run(
        downloads.get_model_transport_status_response(
            "Org/Model", "Q4_K_M", update_cache_path = cache_reference(str(snapshot))
        )
    )

    assert calls["repo"] == ["org/model"]
    assert set(seen) == {"org/model"}
    assert not list((active.hub_cache / "models--Org--Model").iterdir())
    (quants := active.hub_cache / "models--Org--Model" / "snapshots" / "b").mkdir(parents = True)
    (quants / "model-Q4_K_M.gguf").write_bytes(b"GGUF")
    ref = cache_reference(str(snapshot))
    claim = _start(monkeypatch, _body(update_cache_path = ref))[1]["claim"][0]
    assert (claim["variant"], claim["hub_cache"]) == (None, str(other.hub_cache))
    (repo / "blobs").mkdir()
    (repo / "blobs" / "x.incomplete").write_bytes(b"x")
    status = downloads.get_model_transport_status_response("Org/Model", "", update_cache_path = ref)
    assert asyncio.run(status)["has_partial"] is True


def test_gguf_update_rejects_a_copy_outside_known_caches(settings_store, monkeypatch, tmp_path):
    unlisted = tmp_path / "unlisted" / "hub" / "models--Org--Model"
    unlisted.mkdir(parents = True)
    with pytest.raises(HTTPException, match = "selected copy") as exc:
        _start(monkeypatch, _body(gguf_variant = "Q4_K_M", update_cache_path = str(unlisted)))
    assert exc.value.status_code == 400


def test_managed_account_updates_another_cache_copy_into_the_models_folder(
    settings_store, monkeypatch, tmp_path
):
    active = hf_cache_settings.get_hf_cache_paths()
    other = hf_cache_settings.download_cache_paths(str(tmp_path / "other"))
    hf_cache_settings.remember_cache_home(other.cache_home)
    snapshot = other.hub_cache / "models--Org--Model" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    monkeypatch.setattr(downloads.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(downloads.account_access, "account_hf_token", lambda token: token)
    monkeypatch.setattr(downloads.account_access, "authorize_download", lambda *a, **k: None)
    monkeypatch.setattr(
        downloads.account_access, "require_download_progress_access", lambda *a, **k: None
    )

    async def fake_audio_target(repo_id, variant, *_args, **_kwargs):
        return repo_id, variant

    monkeypatch.setattr(downloads, "_audio_cpp_target", fake_audio_target)
    monkeypatch.setattr(
        downloads.gguf_variants, "gguf_variant_blob_hashes", lambda *a, **k: frozenset()
    )
    result, calls = _start(
        monkeypatch, _body(gguf_variant = "Q4_K_M", update_cache_path = str(snapshot))
    )

    assert result["accepted"] is True
    assert calls["claim"][0]["hub_cache"] == str(active.hub_cache)

    def transport_status(repo_id, _variant, _token, *, hub_cache):
        assert (repo_id, hub_cache) == ("Org/Model", active.hub_cache)
        return {"has_partial": False, "last_transport": None, "resumable": False}

    monkeypatch.setattr(downloads, "_variant_transport_status", transport_status)
    asyncio.run(
        downloads.get_model_transport_status_response(
            "Org/Model", "Q4_K_M", update_cache_path = str(snapshot)
        )
    )
    (quants := active.hub_cache / "models--Org--Model" / "snapshots" / "a").mkdir(parents = True)
    (quants / "model-Q4_K_M.GGUF").write_bytes(b"GGUF")
    with pytest.raises(HTTPException, match = "GGUF quants"):
        _start(monkeypatch, _body(update_cache_path = str(snapshot)))


def test_paused_update_in_another_cache_reports_resumable_with_cold_hash_caches(
    settings_store, monkeypatch, tmp_path
):
    from hub.services.models import gguf_variants
    from hub.utils import download_manifest

    other = hf_cache_settings.download_cache_paths(str(tmp_path / "other"))
    hf_cache_settings.remember_cache_home(other.cache_home)
    blob = "c" * 64
    download_manifest.write_manifest(
        "model",
        "Org/Model",
        "Q4_K_M",
        [download_manifest.ExpectedFile("model-Q4_K_M.gguf", 10, blob)],
        "http",
        hub_cache = other.hub_cache,
    )
    for cache in ("_VARIANT_HASH_CACHE", "_VARIANT_REQUIREMENT_CACHE"):
        monkeypatch.setattr(gguf_variants, cache, type(getattr(gguf_variants, cache))())
    monkeypatch.setattr(
        downloads.download_registry, "incomplete_blob_hashes", lambda *a, **k: {blob}
    )
    monkeypatch.setattr(downloads.hf_cache_scan, "is_variant_partial", lambda *a, **k: True)
    monkeypatch.setattr(downloads.hf_cache_scan, "partial_transport_for", lambda *a: "http")

    status = downloads._variant_transport_status(
        "Org/Model", "Q4_K_M", None, hub_cache = other.hub_cache
    )

    assert status["resumable"] is True


def test_update_progress_reads_variant_hashes_from_the_job_cache(
    settings_store, monkeypatch, tmp_path
):
    other = hf_cache_settings.download_cache_paths(str(tmp_path / "other"))
    seen = []

    class _Registry:
        def get_job(self, _key):
            return SimpleNamespace(state = "running")

        def get_job_metadata(self, _key):
            return SimpleNamespace(hub_cache = str(other.hub_cache), scoped_files = ())

    async def fake_progress(**kwargs):
        return kwargs["metadata_resolver"]("Org/Model", None)

    monkeypatch.setattr(downloads, "_registry", _Registry())
    monkeypatch.setattr(downloads.snapshot_progress, "snapshot_progress_response", fake_progress)
    monkeypatch.setattr(downloads.gguf_variants, "gguf_variant_requirements", lambda *a, **k: None)
    monkeypatch.setattr(downloads, "_variant_manifest_decision", lambda *a, **k: ("absent", None))
    monkeypatch.setattr(
        downloads.gguf_variants,
        "gguf_variant_blob_hashes",
        lambda *a, repo_cache_dir = None, **k: seen.append(repo_cache_dir) or frozenset(),
    )

    asyncio.run(downloads.get_gguf_download_progress_response("Org/Model", "Q4_K_M", 10))

    assert seen == [other.hub_cache / "models--Org--Model"]
