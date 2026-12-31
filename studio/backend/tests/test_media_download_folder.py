# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A picture or video model in a folder other than the Models folder is planned and loaded from there."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import media_folder, media_model_index, model_cache_search
from hub.services.models import account_access
from utils import hf_cache_settings as settings

pytestmark = pytest.mark.usefixtures("tmp_cache_home_allowed")

MODEL, BASE = "unsloth/Tiny-Image-GGUF", "unsloth/Tiny-Image"
SIZES = {MODEL: 100, BASE: 40}


@pytest.fixture(autouse = True)
def folders(monkeypatch, tmp_path):
    store = {}
    monkeypatch.setattr(settings, "_EXPLICIT_CACHE_ENV", {})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(
        "storage.studio_db.get_app_setting", lambda key, fallback = None: store.get(key, fallback)
    )
    monkeypatch.setattr(
        "storage.studio_db.upsert_app_settings", lambda values: store.update(values) or values
    )
    monkeypatch.setattr("storage.studio_db.list_scan_folders", list)
    monkeypatch.setattr(account_access, "managed_account", lambda: False)
    monkeypatch.setattr(media_folder, "_last", {})
    for memo in ("_location_rows_memo", "_location_listings_memo"):
        monkeypatch.setattr(model_cache_search, memo, {})
    models, usb = tmp_path / "models", tmp_path / "usb"
    settings.set_hf_cache_home(str(models))
    (usb / "hub").mkdir(parents = True)
    return SimpleNamespace(models = models, usb = usb)


def _has(home: Path, *repos: str) -> None:
    for repo in repos:
        (home / "hub" / f"models--{repo.replace('/', '--')}").mkdir(parents = True)


def _plan() -> dict:
    """As the engines do: files are looked for in the active cache, then in the default one."""
    hub = Path(settings.active_hf_hub_cache())
    missing = [r for r in SIZES if not (hub / f"models--{r.replace('/', '--')}").is_dir()]
    return {
        "entries": [{"repo_id": r, "files": ["f"], "bytes": SIZES[r]} for r in missing],
        "total_bytes": sum(SIZES[r] for r in missing),
    }


def _request(**fields):
    return SimpleNamespace(
        **{"model_path": MODEL, "gguf_filename": "a.gguf", "download_dir": None, **fields}
    )


def _missing(plan: dict) -> list[str]:
    return [entry["repo_id"] for entry in plan["entries"]]


def test_a_fresh_download_goes_to_the_chosen_folder(folders):
    plan = media_folder.plan_in_best_folder(_plan, MODEL, str(folders.usb))
    assert _missing(plan) == [MODEL, BASE]
    assert plan["download_dir"] == str(folders.usb)
    assert media_folder.plan_in_best_folder(_plan, MODEL, None).get("download_dir") is None


def test_files_already_in_another_folder_are_not_downloaded_again(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    for chosen in (None, str(folders.usb)):
        plan = media_folder.plan_in_best_folder(_plan, MODEL, chosen)
        assert plan["entries"] == [] and plan["download_dir"] == str(folders.usb)


def test_the_folder_that_lacks_the_least_is_used(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, BASE)
    _has(folders.models, MODEL)
    plan = media_folder.plan_in_best_folder(_plan, MODEL, str(folders.usb))
    assert _missing(plan) == [BASE] and plan.get("download_dir") is None


def test_a_complete_models_folder_asks_no_other(folders):
    _has(folders.models, MODEL, BASE)
    asked = []
    media_folder.plan_in_best_folder(lambda: asked.append(1) or _plan(), MODEL, str(folders.usb))
    assert asked == [1]


def test_an_unplugged_folder_is_left_for_the_download_to_report(folders):
    gone = folders.usb.parent / "gone"
    plan = media_folder.plan_in_best_folder(_plan, MODEL, str(gone))
    assert plan["download_dir"] == str(gone) and not gone.exists()


def test_a_managed_account_gets_no_folder(folders, monkeypatch):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    assert (
        media_folder.plan_in_best_folder(_plan, MODEL, str(folders.usb)).get("download_dir") is None
    )
    with media_folder.load_folder("image", _request(download_dir = str(folders.usb))):
        assert settings.active_hf_hub_cache() == str(folders.models / "hub")


def test_a_load_reads_the_folder_and_its_thread_does_too(folders):
    settings.remember_cache_home(folders.usb)
    seen = []
    with media_folder.load_folder("image", _request(download_dir = str(folders.usb))):
        body = settings.carry_media_hub_cache(lambda: seen.append(settings.active_hf_hub_cache()))
        assert settings.models_folder_paths().hub_cache == folders.models / "hub"
        assert settings.known_hf_hub_caches()[0] == folders.models / "hub"
    worker = threading.Thread(target = body)
    worker.start()
    worker.join()
    assert seen == [str(folders.usb / "hub")]
    assert settings.active_hf_hub_cache() == str(folders.models / "hub")


def test_a_reload_without_a_folder_keeps_the_last_one(folders):
    settings.remember_cache_home(folders.usb)
    usb, models = str(folders.usb / "hub"), str(folders.models / "hub")

    def reads(**fields) -> str:
        with media_folder.load_folder("image", _request(**fields)):
            return settings.active_hf_hub_cache()

    assert reads(download_dir = str(folders.usb)) == usb
    assert reads() == usb
    # "" is the Models folder, and ends it.
    assert reads(download_dir = "") == models
    assert reads() == models
    reads(download_dir = str(folders.usb))
    assert reads(gguf_filename = "b.gguf") == models


@pytest.mark.parametrize("known", [False, True])
def test_a_load_refuses_a_folder_it_cannot_use(folders, known):
    other = folders.usb.parent / "other"
    if known:
        settings.remember_cache_home(other)
    with pytest.raises(HTTPException) as refused:
        media_folder.load_folder("video", _request(download_dir = str(other)))
    assert refused.value.status_code == 400
    assert ("Connect the drive" in refused.value.detail) is known


def test_a_model_asked_for_by_name_carries_its_folder(folders):
    snapshot = folders.usb / "hub" / "models--unsloth--Tiny-Image" / "snapshots" / ("a" * 40)
    row = SimpleNamespace(source = "hf_cache", active_cache = False, path = str(snapshot))
    assert media_model_index._other_hub_cache(row) == folders.usb / "hub"
    row.active_cache = True
    assert media_model_index._other_hub_cache(row) is None


def test_the_shared_file_fetch_reads_the_folder_then_the_models_folder(folders, monkeypatch):
    from huggingface_hub import constants
    from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

    def put(home: Path, repo: str) -> str:
        repo_dir = home / "hub" / f"models--{repo.replace('/', '--')}"
        file = repo_dir / "snapshots" / ("a" * 40) / "f.safetensors"
        file.parent.mkdir(parents = True)
        file.write_bytes(b"x")
        (repo_dir / "refs").mkdir()
        (repo_dir / "refs" / "main").write_text("a" * 40)
        return str(file)

    there, here = put(folders.usb, MODEL), put(folders.models, BASE)
    # huggingface_hub keeps the Models folder of the server's start.
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(folders.models / "hub"))

    def fetch(repo: str) -> str:
        return hf_hub_download_with_xet_fallback(
            repo,
            "f.safetensors",
            None,
            cache_dir = settings.active_hf_hub_cache(),
            local_files_only = True,
            reuse_other_cache_root = True,
        )

    with settings.media_hub_cache(folders.usb / "hub"):
        assert [Path(fetch(MODEL)), Path(fetch(BASE))] == [Path(there), Path(here)]
    with pytest.raises(Exception, match = "local_files_only|disk cache"):
        fetch(MODEL)
