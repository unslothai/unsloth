# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import media_folder, media_model_index, model_cache_search
from hub.services.models import account_access
from utils import hf_cache_settings as settings

MODEL, BASE = "unsloth/Tiny-Image-GGUF", "unsloth/Tiny-Image"
SIZES = {MODEL: 100, BASE: 40}


@pytest.fixture(autouse = True)
def folders(tmp_cache_home_allowed, monkeypatch, tmp_path):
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
    for memo in ("_location_rows_memo", "_location_listings_memo"):
        monkeypatch.setattr(model_cache_search, memo, {})
    models, usb = tmp_path / "models", tmp_path / "usb"
    settings.set_hf_cache_home(str(models))
    (usb / "hub").mkdir(parents = True)
    return SimpleNamespace(models = models, usb = usb, store = store)


def _has(home: Path, *repos: str) -> None:
    for repo in repos:
        (home / "hub" / f"models--{repo.replace('/', '--')}").mkdir(parents = True)


def _plan() -> dict:
    hub = Path(settings.active_hf_hub_cache())
    missing = [r for r in SIZES if not (hub / f"models--{r.replace('/', '--')}").is_dir()]
    return {
        "entries": [{"repo_id": r, "files": ["f"], "bytes": SIZES[r]} for r in missing],
        "total_bytes": sum(SIZES[r] for r in missing),
    }


def _request(download_dir = None, **fields):
    return SimpleNamespace(
        **{
            "model_path": MODEL,
            "gguf_filename": "a.gguf",
            "download_dir": None if download_dir is None else str(download_dir),
            "same_folder": False,
            **fields,
        }
    )


def _planned(download_dir = None, **fields) -> dict:
    return media_folder.plan_in_best_folder(_plan, _request(download_dir), **fields)


def _reads(
    download_dir = None,
    *,
    api = False,
    **fields,
) -> Path:
    with media_folder.load_folder(_request(download_dir, **fields), api):
        return Path(settings.active_hf_hub_cache())


def _missing(plan: dict) -> list[str]:
    return [entry["repo_id"] for entry in plan["entries"]]


def test_a_fresh_download_goes_to_the_chosen_folder(folders):
    settings.remember_cache_home(folders.usb)
    plan = _planned(folders.usb)
    assert _missing(plan) == [MODEL, BASE]
    assert plan["download_dir"] == str(folders.usb)
    assert {entry["download_dir"] for entry in plan["entries"]} == {str(folders.usb)}
    assert _planned("").get("download_dir") is None


def test_files_already_in_another_folder_are_not_downloaded_again(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    for chosen in ("", folders.usb):
        plan = _planned(chosen)
        assert plan["entries"] == [] and plan["download_dir"] == str(folders.usb)


def test_a_part_in_one_folder_does_not_hide_the_whole_in_the_other(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.models, BASE)
    _has(folders.usb, MODEL, BASE)
    assert _planned("")["download_dir"] == str(folders.usb)


def test_the_folder_that_lacks_the_least_is_used(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, BASE)
    _has(folders.models, MODEL)
    plan = _planned(folders.usb)
    assert _missing(plan) == [BASE] and plan.get("download_dir") is None


def test_a_request_without_a_folder_is_as_before(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    asked = []

    def plan() -> dict:
        asked.append(settings.active_hf_hub_cache())
        return _plan()

    assert media_folder.plan_in_best_folder(plan, _request()) == _plan()
    assert asked == [str(folders.models / "hub")]
    assert _reads(folders.usb) == folders.usb / "hub"
    assert _reads() == folders.models / "hub"


def test_a_complete_models_folder_asks_no_other(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.models, MODEL, BASE)
    asked = []
    media_folder.plan_in_best_folder(lambda: asked.append(1) or _plan(), _request(folders.usb))
    assert asked == [1]


def _outside(folders, tmp_path) -> dict[str, str]:
    other = tmp_path / "other"
    (other / "hub").mkdir(parents = True)
    return {
        "outside the list": str(other),
        "with ..": f"{folders.usb}{os.sep}..{os.sep}usb",
        "relative": "usb",
        "below a known one": str(folders.usb / "hub"),
        "symlink": str(tmp_path / "link"),
    }


@pytest.mark.parametrize("case", ["outside the list", "with ..", "relative", "below a known one"])
def test_a_folder_unsloth_does_not_know_is_refused(folders, tmp_path, case):
    settings.remember_cache_home(folders.usb)
    asked = _outside(folders, tmp_path)[case]
    for use in (_planned, _reads):
        with pytest.raises(HTTPException) as refused:
            use(asked)
        assert refused.value.status_code == 400
        assert refused.value.headers == media_folder.UNKNOWN_FOLDER_HEADERS


def test_a_symlink_counts_as_the_folder_it_leads_to(folders, tmp_path):
    settings.remember_cache_home(folders.usb)
    link = tmp_path / "link"
    try:
        link.symlink_to(_outside(folders, tmp_path)["outside the list"], target_is_directory = True)
    except OSError:
        pytest.skip("no permission for symlinks")
    with pytest.raises(HTTPException):
        _reads(link)
    link.unlink()
    link.symlink_to(folders.usb, target_is_directory = True)
    assert _reads(link) == folders.usb / "hub"


def test_another_account_neither_learns_nor_uses_a_folder(folders, monkeypatch):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    assert _reads(folders.usb) == folders.usb / "hub"
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    assert _planned(folders.usb) == _plan()
    assert _reads(same_folder = True) == folders.models / "hub"
    with pytest.raises(HTTPException) as refused:
        _reads(folders.usb)
    assert refused.value.status_code == 403


def test_an_api_key_learns_no_folder(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    _reads(folders.usb)
    assert _planned(folders.usb, via_api_key = True) == _plan()
    assert _reads(api = True, same_folder = True) == folders.models / "hub"


def test_a_load_reads_the_folder_and_its_thread_does_too(folders):
    settings.remember_cache_home(folders.usb)
    seen = []
    with media_folder.load_folder(_request(folders.usb)):
        body = settings.carry_media_hub_cache(lambda: seen.append(settings.active_hf_hub_cache()))
        assert settings.models_folder_paths().hub_cache == folders.models / "hub"
        assert settings.known_hf_hub_caches()[0] == folders.models / "hub"
    worker = threading.Thread(target = body)
    worker.start()
    worker.join()
    assert seen == [str(folders.usb / "hub")]
    assert settings.active_hf_hub_cache() == str(folders.models / "hub")


def test_a_reload_finds_the_folder_of_the_last_load(folders):
    settings.remember_cache_home(folders.usb)
    _reads(folders.usb)
    assert _reads(same_folder = True) == folders.usb / "hub"
    assert _reads(same_folder = True, gguf_filename = "b.gguf") == folders.models / "hub"
    _reads("")
    assert _reads(same_folder = True) == folders.models / "hub"


def test_an_unplugged_drive_is_named_and_nothing_falls_back(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    _reads(folders.usb)
    away = folders.usb.rename(folders.usb.parent / "away")
    for chosen, goes_to in (("", None), (folders.usb, str(folders.usb))):
        plan = _planned(chosen)
        assert plan.get("download_dir") == goes_to
        assert f"It was in {folders.usb}" in plan["folder_notice"]
    for request in ({"download_dir": folders.usb}, {"same_folder": True}):
        with pytest.raises(HTTPException) as refused:
            _reads(**request)
        assert f"It was in {folders.usb}" in refused.value.detail
    assert not folders.usb.exists()
    away.rename(folders.usb)
    assert _planned("")["entries"] == []


def test_a_long_path_and_another_case_of_the_drive_letter(folders, tmp_path):
    home = tmp_path.joinpath(*(["a long folder name for models on another drive"] * 5))
    try:
        (home / "hub").mkdir(parents = True)
    except OSError:
        pytest.skip("long paths are off on this Windows")
    assert len(str(home)) > 260
    settings.remember_cache_home(home)
    assert _reads(home) == home / "hub"
    if sys.platform == "win32":
        drive, rest = os.path.splitdrive(str(home))
        assert _reads(drive.swapcase() + rest) == home / "hub"
        assert _reads(str(home).replace("\\", "/")) == home / "hub"


def _row(home: Path, **fields):
    snapshot = home / "hub" / "models--unsloth--Tiny-Image" / "snapshots" / ("a" * 40)
    return SimpleNamespace(
        **{
            "source": "hf_cache",
            "active_cache": False,
            "model_id": BASE,
            "path": str(snapshot),
            **fields,
        }
    )


def test_a_model_asked_for_by_name_carries_its_folder(folders, monkeypatch):
    row = _row(folders.usb)
    assert media_model_index._other_hub_cache(row) == folders.usb / "hub"
    assert media_model_index._other_hub_cache(_row(folders.usb, active_cache = True)) is None
    by_name = media_model_index.MediaModelPick(BASE, BASE, hub_cache = folders.usb / "hub")
    by_path = media_model_index.MediaModelPick(BASE, row.path, hub_cache = folders.usb / "hub")
    Path(row.path).mkdir(parents = True)
    (Path(row.path) / "model_index.json").write_text("{}")
    assert (by_name.reads_from, by_path.reads_from) == (folders.usb / "hub", None)
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    assert media_model_index._other_hub_cache(row) is None


@pytest.mark.parametrize("companions", ["usb", "models"])
@pytest.mark.parametrize("name", ["z-image-turbo-Q4_K_M.gguf", "z_image_turbo.safetensors"])
def test_an_api_switch_finds_the_encoder_and_vae_of_a_model_in_the_folder(
    folders, monkeypatch, name, companions
):
    """Windows without symlinks: the checkpoint is a regular file and opens by its path."""
    from huggingface_hub import constants
    from core.inference import media_auto_switch, media_locality, sd_cpp_backend
    from core.inference.gpu_arbiter import DIFFUSION
    from hub.services.models import local_inventory

    def text(value: bytes) -> bytes:
        return struct.pack("<Q", len(value)) + value

    def put(home: Path, repo: str, file: str, data: bytes) -> None:
        repo_dir = home / "hub" / f"models--{repo.replace('/', '--')}"
        path = repo_dir / "snapshots" / ("a" * 40) / file
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(data)
        (repo_dir / "refs").mkdir(exist_ok = True)
        (repo_dir / "refs" / "main").write_text("a" * 40)

    active = folders.models / "hub"
    active.mkdir(parents = True, exist_ok = True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(active))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    engine = sd_cpp_backend.SdCppDiffusionBackend()
    monkeypatch.setattr(engine, "_preflight_companion_repos", lambda *a: None)
    monkeypatch.setattr(engine, "_plan_file_sizes", lambda *a: {})
    monkeypatch.setattr(media_locality, "planners_for", lambda *a, **kw: [engine])
    monkeypatch.setattr(media_locality, "plan_gpu_ordinal", lambda *a: None)

    keys = ("layers.0.attention.to_q.weight", "cap_embedder.0.weight", "x_embedder.weight")
    entry = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    header = {k: {**entry, "data_offsets": [4 * i, 4 * i + 4]} for i, k in enumerate(keys)}
    arch = text(b"general.architecture") + struct.pack("<I", 8)
    gguf = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + arch
    dit = text(json.dumps(header).encode()) + bytes(12)
    model = (
        "unsloth/Z-Image-Turbo-GGUF" if name.endswith(".gguf") else "someone/Z-Image-Turbo-tuned"
    )
    put(folders.usb, model, name, gguf + text(b"lumina2") if name.endswith(".gguf") else dit)
    rows = local_inventory._scan_hf_cache(
        folders.usb / "hub", active_cache = False, active_hub_cache = active
    )
    monkeypatch.setattr("routes.models.collect_local_models", lambda *a, **kw: rows)
    media_model_index.invalidate_index()
    try:
        pick = media_auto_switch._resolve_pick(DIFFUSION, model, media_model_index.IMAGE_TASK)
        assert Path(pick.model_path).is_absolute()

        def missing() -> int:
            return media_locality.cached_build(DIFFUSION, pick)[0]

        assert missing() != 0
        asked = media_locality.normalized_pick(pick)
        with settings.media_hub_cache(pick.hub_cache):
            plan = engine.download_plan(
                asked.model_path, gguf_filename = asked.gguf_filename, model_kind = asked.model_kind
            )
        parts = [(entry["repo_id"], file) for entry in plan["entries"] for file in entry["files"]]
        assert len(parts) == 2
        for repo, file in parts:
            data = gguf + text(b"qwen3") if file.endswith(".gguf") else b"vae"
            put(getattr(folders, companions), repo, file, data)
        assert missing() == 0
    finally:
        media_model_index.invalidate_index()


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


@pytest.mark.parametrize(
    "damaged", [[1], "x", {f"{MODEL.lower()}|a.gguf": 5}, {f"{MODEL.lower()}|a.gguf": "usb"}]
)
def test_a_damaged_memory_of_the_last_folder_is_ignored(folders, damaged):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    folders.store[media_folder._REMEMBERED_KEY] = damaged
    assert _planned("")["download_dir"] == str(folders.usb)
    assert _reads(same_folder = True) == folders.models / "hub"


def test_a_remembered_folder_unsloth_no_longer_knows_is_not_read(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL, BASE)
    _reads(folders.usb)
    del folders.store[settings.DOWNLOAD_HOMES_SETTING_KEY]
    assert _planned("") == _plan()
    assert _reads(same_folder = True) == folders.models / "hub"


def test_lookups_in_the_folder_and_beside_it_do_not_share_their_locations(folders):
    settings.remember_cache_home(folders.usb)
    _has(folders.usb, MODEL)
    _has(folders.models, BASE)

    def found(repo: str) -> bool:
        name = f"models--{repo.replace('/', '--')}"
        return bool(
            model_cache_search.find_in_hub_caches(repo, lambda hub: (hub / name).is_dir() or None)
        )

    for _ in range(2):
        assert found(MODEL) and found(BASE)
        with settings.media_hub_cache(folders.usb / "hub"):
            assert found(MODEL) and found(BASE)


def test_a_network_path_is_refused_before_windows_signs_in_to_it(folders, monkeypatch):
    settings.remember_cache_home(folders.usb)
    monkeypatch.setattr(media_folder, "is_share_outside", lambda path, *roots: folders.usb in roots)
    monkeypatch.setattr(media_folder, "in_time", lambda *_: pytest.fail("the path was touched"))
    with pytest.raises(HTTPException) as refused:
        _reads(r"\\host\share")
    assert refused.value.headers == media_folder.UNKNOWN_FOLDER_HEADERS


def test_adding_a_folder_answers_no_path_and_refuses_a_blank_one(folders, monkeypatch):
    import asyncio
    from hub.routes.inventory import register_download_folder
    from hub.schemas.downloads import DownloadFolderRequest

    def add(folder: str) -> dict:
        return asyncio.run(
            register_download_folder(DownloadFolderRequest(download_dir = folder), "u")
        )

    with pytest.raises(HTTPException) as refused:
        add(" ")
    assert refused.value.status_code == 400
    monkeypatch.setattr(
        "hub.services.models.local_inventory.add_scan_folder_response", lambda _path: {}
    )
    assert add(str(folders.usb)) == {"status": "added"}
    assert _reads(folders.usb) == folders.usb / "hub"


def test_a_copy_on_a_second_card_reads_the_folder_of_the_load(folders, monkeypatch):
    from core.inference import diffusion_card_replicas as replicas

    seen = []
    monkeypatch.setattr(replicas, "replica_card_limit_mib", lambda _card: 1)
    monkeypatch.setattr(
        replicas.ReplicaProcess,
        "start",
        lambda *_a, **_k: seen.append(settings.active_hf_hub_cache()) or {},
    )
    with settings.media_hub_cache(folders.usb / "hub"):
        record = replicas.LoadReplicas(token = 1, child_kwargs = {})
    pool = SimpleNamespace(
        publish_server = lambda *_: True,
        plan = SimpleNamespace(need_mib = None),
        current_load_kwargs = dict,
        note_started = lambda *_: None,
        check_dispatch = None,
        closed = False,
    )
    owner = replicas._PrimaryOwner(None, {}, hub_cache = getattr(record, "hub_cache", None))
    owner._start_replica(pool, SimpleNamespace(ordinal = 1), False)
    assert seen == [str(folders.usb / "hub")]
