# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from core.inference import (
    diffusion_segment,
    model_cache_search,
    stt_ggml_sidecar,
    stt_mtmd_sidecar,
    stt_sidecar,
)
from core.inference import flux3_prompt_upsampler as pup
from utils import hf_cache_settings, hidden_models

# Taken before any fixture replaces it.
_KNOWN_CACHE_CANDIDATES = hf_cache_settings.known_hf_hub_cache_candidates

_SHA = "a" * 40
_MODEL_ID = "qwen3-asr-1.7b"
_SPEC = stt_mtmd_sidecar.MTMD_STT_MODELS[_MODEL_ID]


# Healthy folders get the same budget: a busy runner can need 0.2 s for one.
_BUDGET_S, _HANG_S = 1.0, 10


def _record_given_up(monkeypatch) -> list[str]:
    from hub.services.models import local_inventory

    given_up, real = [], local_inventory._abandon_custom_folder_scan
    monkeypatch.setattr(
        local_inventory,
        "_abandon_custom_folder_scan",
        lambda path, *rest: given_up.append(path) or real(path, *rest),
    )
    return given_up


def _forget_custom_folder_memos(monkeypatch):
    for name in ("_location_rows_memo", "_location_listings_memo"):
        monkeypatch.setattr(model_cache_search, name, {})


@pytest.fixture
def caches(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    active = tmp_path / "active"
    active.mkdir()
    known: list[Path] = [active]
    folders: list[dict] = []
    roots = {"legacy": tmp_path / "legacy" / "hub", "default": tmp_path / "default" / "hub"}
    monkeypatch.setattr(stt_sidecar, "_active_hf_hub_cache", lambda: active)
    monkeypatch.setattr(
        "utils.hf_cache_settings.known_hf_hub_cache_candidates", lambda: list(known)
    )
    monkeypatch.setattr("hub.utils.paths.legacy_hf_cache_dir", lambda: roots["legacy"])
    monkeypatch.setattr("hub.utils.paths.hf_default_cache_dir", lambda: roots["default"])
    monkeypatch.setattr("storage.studio_db.list_scan_folders", lambda: list(folders))
    _forget_custom_folder_memos(monkeypatch)
    stt_mtmd_sidecar._forget_downloaded_probe()
    yield {"active": active, "known": known, "folders": folders, **roots}
    stt_mtmd_sidecar._forget_downloaded_probe()


def _register(
    caches,
    folder: Path,
    recursive: bool = False,
) -> None:
    caches["folders"].append({"path": str(folder), "recursive": recursive})


def _hub_tree(hub: Path, repo: str, files: dict[str, bytes]) -> Path:
    repo_dir = hub / f"models--{repo.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / _SHA
    snapshot.mkdir(parents = True)
    for name, data in files.items():
        (snapshot / name).write_bytes(data)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(_SHA)
    return snapshot


def _asr_tree(hub: Path) -> Path:
    return _hub_tree(hub, _SPEC.repo, {_SPEC.model_file: b"GGUF", _SPEC.mmproj_file: b"GGUF"})


def _asr_pair(directory: Path, *, mmproj: bool = True) -> None:
    directory.mkdir(parents = True, exist_ok = True)
    (directory / _SPEC.model_file).write_bytes(b"GGUF")
    if mmproj:
        (directory / _SPEC.mmproj_file).write_bytes(b"GGUF")


def _paths():
    return stt_mtmd_sidecar._cached_model_paths(_MODEL_ID)


@pytest.mark.parametrize("layout", ["folder", "registered HF_HOME"])
def test_cache_tree_moved_into_a_custom_folder_is_found(caches, tmp_path, layout):
    folder = tmp_path / "custom"
    snapshot = _asr_tree(folder if layout == "folder" else folder / "hub")
    _register(caches, folder)
    assert _paths() == (str(snapshot / _SPEC.model_file), str(snapshot / _SPEC.mmproj_file))
    assert stt_mtmd_sidecar.is_model_downloaded(_MODEL_ID) is True


@pytest.mark.parametrize("root", ["previous Models folder", "legacy", "default"])
def test_other_known_caches_are_searched_like_chat_loads(caches, tmp_path, root):
    hub = tmp_path / "previous" / "hub" if root == "previous Models folder" else caches[root]
    snapshot = _asr_tree(hub)
    if root == "previous Models folder":
        caches["known"].append(hub)
    assert _paths()[0] == str(snapshot / _SPEC.model_file)


@pytest.mark.parametrize(
    "where, recursive, found",
    [
        ("", False, True),
        ("asr", False, True),
        ("audio/asr", True, True),
        # The Model Hub's LM Studio scan lists <publisher>/<model>/ in any custom folder.
        ("audio/asr", False, True),
        ("a/b/asr", True, True),
        ("a/b/asr", False, False),
    ],
)
def test_loose_pair_is_found_where_the_model_hub_lists_loose_ggufs(
    caches, tmp_path, where, recursive, found
):
    folder = tmp_path / "custom"
    _asr_pair(folder / where)
    _register(caches, folder, recursive)
    expected = (str(folder / where / _SPEC.model_file), str(folder / where / _SPEC.mmproj_file))
    assert _paths() == (expected if found else None)


def test_loose_model_without_its_mmproj_is_not_downloaded(caches, tmp_path):
    _asr_pair(tmp_path / "custom", mmproj = False)
    _register(caches, tmp_path / "custom")
    assert _paths() is None
    assert stt_mtmd_sidecar.is_model_downloaded(_MODEL_ID) is False


def test_active_cache_wins_and_a_hit_there_reads_no_custom_folder(caches, monkeypatch, tmp_path):
    active_snapshot = _asr_tree(caches["active"])
    _asr_tree(tmp_path / "custom")
    reads = []
    monkeypatch.setattr(
        "storage.studio_db.list_scan_folders",
        lambda: reads.append(1) or [{"path": str(tmp_path / "custom"), "recursive": False}],
    )
    assert _paths()[0] == str(active_snapshot / _SPEC.model_file)
    assert reads == []
    assert stt_sidecar._find_complete_cached_snapshot("tiny") is None
    assert reads == [1]


def test_explicit_cache_keeps_the_single_root_download_check(caches, tmp_path):
    _asr_tree(tmp_path / "custom")
    _asr_pair(tmp_path / "loose")
    _register(caches, tmp_path / "custom")
    _register(caches, tmp_path / "loose")
    assert _paths() is not None
    assert (
        stt_mtmd_sidecar._cached_model_paths(_MODEL_ID, hub_cache = caches["active"], revision = _SHA)
        is None
    )
    assert stt_mtmd_sidecar._cached_model_paths(_MODEL_ID, hub_cache = caches["active"]) is None


def test_load_uses_the_moved_files(caches, tmp_path):
    _asr_pair(tmp_path / "custom")
    _register(caches, tmp_path / "custom")
    model, mmproj = stt_mtmd_sidecar.MtmdSttSidecar(keep_alive_seconds = 0)._ensure_model_downloaded(
        _MODEL_ID
    )
    assert Path(model).parent == tmp_path / "custom" and Path(mmproj).name == _SPEC.mmproj_file


def test_whisper_engines_find_moved_cache_trees(caches, monkeypatch, tmp_path):
    repo, filename = (
        stt_ggml_sidecar.GGML_STT_REPOS["tiny"],
        stt_ggml_sidecar.GGML_STT_MODELS["tiny"],
    )
    ggml = _hub_tree(tmp_path / "custom", repo, {filename: b"ggml"})
    _register(caches, tmp_path / "custom")
    assert stt_ggml_sidecar._cached_model_path("tiny") == str(ggml / filename)
    assert stt_ggml_sidecar._cached_model_path("tiny", hub_cache = caches["active"]) is None

    previous = tmp_path / "previous" / "hub"
    snapshot = _hub_tree(
        previous,
        stt_sidecar.STT_MODELS["tiny"],
        {
            "config.json": json.dumps({"model_type": "whisper"}).encode(),
            "preprocessor_config.json": b"{}",
            "tokenizer.json": b"{}",
            "model.safetensors": b"weights",
        },
    )
    assert stt_sidecar.is_model_downloaded("tiny") is False
    caches["known"].append(previous)
    _forget_custom_folder_memos(monkeypatch)
    assert stt_sidecar._find_complete_cached_snapshot("tiny") == snapshot.resolve()


def test_hidden_names_match_the_catalogue_and_the_model_hub_scan():
    from hub.services.models import local_inventory

    expected = {
        name.lower()
        for spec in stt_mtmd_sidecar.MTMD_STT_MODELS.values()
        for name in (spec.model_file, spec.mmproj_file)
    }
    assert hidden_models._HIDDEN_STT_FILENAMES_LOWER == expected
    assert set(hidden_models._MODEL_PAYLOAD_SUFFIXES) == set(local_inventory._PAYLOAD_SUFFIXES)


def test_loose_asr_files_and_their_folder_are_hidden_from_chat(tmp_path):
    folder = tmp_path / "asr"
    _asr_pair(folder)
    assert hidden_models.is_hidden_model(str(folder / _SPEC.model_file)) is True
    assert hidden_models.is_hidden_model("C:\\Models\\" + _SPEC.model_file) is True
    assert hidden_models.is_hidden_model(str(folder)) is True
    (tmp_path / "empty").mkdir()
    assert hidden_models.is_hidden_model(str(tmp_path / "empty")) is False


@pytest.mark.parametrize("other", [("Qwen3-8B-Q4_K_M.gguf",), ("config.json", "model.safetensors")])
def test_a_folder_holding_another_model_beside_the_pair_stays_visible(tmp_path, other):
    folder = tmp_path / "mixed"
    _asr_pair(folder)
    for name in other:
        (folder / name).write_bytes(b"{}")
    assert hidden_models.is_hidden_model(str(folder)) is False
    assert hidden_models.is_hidden_model(str(folder / other[-1])) is False


def test_a_status_poll_lists_a_custom_folder_once_and_probes_only_candidates(
    caches, monkeypatch, tmp_path
):
    from hub.services.models import local_inventory

    folder = tmp_path / "custom"
    for index in range(30):
        (folder / f"group{index // 10}" / f"model{index}").mkdir(parents = True)
    (folder / "group0" / "model0" / _SPEC.model_file).write_bytes(b"GGUF")
    _register(caches, folder, recursive = True)
    bounded, probes = [], []
    real_bounded = local_inventory.run_custom_folder_bounded_sync
    monkeypatch.setattr(
        local_inventory,
        "run_custom_folder_bounded_sync",
        lambda raw, work, *rest: bounded.append(raw) or real_bounded(raw, work, *rest),
    )
    monkeypatch.setattr(stt_mtmd_sidecar, "_pair_in", lambda *args: probes.append(args))
    for _ in range(2):
        stt_mtmd_sidecar._forget_downloaded_probe()
        assert not any(stt_sidecar.is_model_downloaded(m) for m in stt_sidecar.STT_MODELS)
        assert not any(
            stt_mtmd_sidecar.is_model_downloaded(m) for m in stt_mtmd_sidecar.MTMD_STT_MODELS
        )
        assert all(
            stt_ggml_sidecar._cached_model_path(m) is None for m in stt_ggml_sidecar.GGML_STT_MODELS
        )
    assert str(folder) in bounded and len(bounded) == len(set(bounded))
    assert probes == []


@pytest.mark.parametrize("stall", ["folder walk", "loose file check", "Hub cache probe"])
def test_a_hung_custom_folder_is_skipped_within_the_hub_budget(
    caches, monkeypatch, tmp_path, stall
):
    from hub.services.models import local_inventory
    from utils.paths.scan_folder_health import STATUS_SLOW, scan_folder_status

    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", _BUDGET_S)
    given_up = _record_given_up(monkeypatch)
    hung, good = tmp_path / "hung", tmp_path / "good"
    hung.mkdir()
    _asr_pair(good)
    _register(caches, hung, recursive = stall == "folder walk")
    _register(caches, good)
    release = threading.Event()

    def stall_on_hung(real):
        def wrapper(first, *args, **kwargs):
            if first == hung or kwargs.get("hub_cache") == hung:
                release.wait(_HANG_S)
            return real(first, *args, **kwargs)

        return wrapper

    if stall == "folder walk":
        monkeypatch.setattr(local_inventory, "nested_scan_roots", stall_on_hung(lambda path: []))
    elif stall == "loose file check":
        _asr_pair(hung)
        monkeypatch.setattr(stt_mtmd_sidecar, "_pair_in", stall_on_hung(stt_mtmd_sidecar._pair_in))
    else:
        _hub_tree(hung, _SPEC.repo, {})  # incomplete, so the lookup probes its files
        monkeypatch.setattr(
            stt_mtmd_sidecar, "_cached_file", stall_on_hung(stt_mtmd_sidecar._cached_file)
        )
    try:
        started = time.monotonic()
        assert _paths()[0] == str(good / _SPEC.model_file)
        assert time.monotonic() - started < _HANG_S / 2
        assert scan_folder_status(str(hung)) == STATUS_SLOW
        _forget_custom_folder_memos(monkeypatch)
        started = time.monotonic()
        assert _paths()[0] == str(good / _SPEC.model_file)
        assert time.monotonic() - started < _HANG_S / 2
        assert given_up == [str(hung)]
    finally:
        release.set()
        local_inventory._custom_folder_scans[str(hung)][1].result(timeout = 5)


@pytest.mark.parametrize("stall", ["listing", "probe"])
@pytest.mark.parametrize("model_in", ["another previous Models folder", "a custom folder"])
def test_a_hung_previous_models_folder_does_not_hide_other_locations(
    caches, monkeypatch, tmp_path, stall, model_in
):
    from hub.services.models import local_inventory
    from utils.paths.scan_folder_health import STATUS_SLOW, scan_folder_status

    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", _BUDGET_S)
    given_up = _record_given_up(monkeypatch)
    hung = tmp_path / "hung" / "hub"
    _hub_tree(hung, _SPEC.repo, {})  # incomplete, so a lookup probes its files
    caches["known"].append(hung)
    if model_in == "a custom folder":
        _asr_pair(tmp_path / "good")
        _register(caches, tmp_path / "good")
        expected = str(tmp_path / "good" / _SPEC.model_file)
    else:
        healthy = tmp_path / "healthy" / "hub"
        expected = str(_asr_tree(healthy) / _SPEC.model_file)
        caches["known"].append(healthy)
    release = threading.Event()
    if stall == "listing":
        real = model_cache_search._build_cache_listing

        def build_cache_listing(root):
            if root == hung:
                release.wait(_HANG_S)
            return real(root)

        monkeypatch.setattr(model_cache_search, "_build_cache_listing", build_cache_listing)
    else:
        real_file = stt_mtmd_sidecar._cached_file

        def cached_file(
            model_id,
            filename,
            *,
            hub_cache = None,
            revision = None,
        ):
            if hub_cache == hung:
                release.wait(_HANG_S)
            return real_file(model_id, filename, hub_cache = hub_cache, revision = revision)

        monkeypatch.setattr(stt_mtmd_sidecar, "_cached_file", cached_file)
    try:
        started = time.monotonic()
        assert _paths()[0] == expected
        assert time.monotonic() - started < _HANG_S / 2
        assert scan_folder_status(str(hung)) == STATUS_SLOW
        _forget_custom_folder_memos(monkeypatch)
        started = time.monotonic()
        assert _paths()[0] == expected
        assert time.monotonic() - started < _HANG_S / 2
        assert given_up == [str(hung)]
    finally:
        release.set()
        local_inventory._custom_folder_scans[str(hung)][1].result(timeout = 5)


def test_a_dead_stored_models_folder_does_not_hide_a_healthy_one(caches, monkeypatch, tmp_path):
    from hub.services.models import local_inventory

    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", _BUDGET_S)
    dead, healthy = tmp_path / "dead", tmp_path / "healthy"
    snapshot = _asr_tree(healthy / "hub")
    stored = {hf_cache_settings.CACHE_HISTORY_SETTING_KEY: [str(dead), str(healthy)]}
    monkeypatch.setattr(
        "storage.studio_db.get_app_setting", lambda key, default = None: stored.get(key, default)
    )
    monkeypatch.setattr(
        "utils.hf_cache_settings.known_hf_hub_cache_candidates", _KNOWN_CACHE_CANDIDATES
    )
    release = threading.Event()
    real_canonical, real_listing = (
        hf_cache_settings._canonical,
        model_cache_search._build_cache_listing,
    )

    def canonical(path):
        if str(path).startswith(str(dead)):
            release.wait(_HANG_S)
        return real_canonical(path)

    def build_cache_listing(root):
        if str(root).startswith(str(dead)):
            release.wait(_HANG_S)
        return real_listing(root)

    monkeypatch.setattr(hf_cache_settings, "_canonical", canonical)
    monkeypatch.setattr(model_cache_search, "_build_cache_listing", build_cache_listing)
    try:
        started = time.monotonic()
        assert _paths()[0] == str(snapshot / _SPEC.model_file)
        assert time.monotonic() - started < _HANG_S / 2
    finally:
        release.set()
        for key, (_, future) in list(local_inventory._custom_folder_scans.items()):
            if str(dead) in key:
                future.result(timeout = 5)


def test_known_caches_are_listed_without_resolving_them(monkeypatch):
    """Resolving a stored Models folder on a dead mount hangs, so paths are taken as written."""
    from utils import hf_cache_settings

    monkeypatch.setattr(hf_cache_settings, "_stored_cache_home_value", lambda: "/mnt/dead/models")
    monkeypatch.setattr(hf_cache_settings, "_stored_path_values", lambda key: ["/mnt/dead/old"])
    real = hf_cache_settings._canonical

    def canonical(path):
        assert "dead" not in Path(path).parts, f"resolved {path}"
        return real(path)

    monkeypatch.setattr(hf_cache_settings, "_canonical", canonical)
    candidates = hf_cache_settings.known_hf_hub_cache_candidates()
    assert Path("/mnt/dead/models/hub") in candidates and Path("/mnt/dead/old/hub") in candidates


def test_a_known_cache_registered_as_a_custom_folder_is_listed_both_ways(caches, tmp_path):
    """The repos-only listing as a known cache must not replace the custom folder listing."""
    previous = tmp_path / "previous" / "hub"
    previous.mkdir(parents = True)
    _asr_pair(previous / "asr")
    caches["known"].append(previous)
    _register(caches, previous)
    assert _paths() == (
        str(previous / "asr" / _SPEC.model_file),
        str(previous / "asr" / _SPEC.mmproj_file),
    )


def test_one_accounts_custom_folder_is_not_anothers(monkeypatch, tmp_path):
    from storage import studio_db
    from utils.account_context import AccountContext, run_as
    from utils.paths.storage_roots import workspace_root

    alice, bob = AccountContext("a" * 32, "alice"), AccountContext("b" * 32, "bob")
    active = tmp_path / "active"
    active.mkdir()
    monkeypatch.setattr(stt_sidecar, "_active_hf_hub_cache", lambda: active)
    monkeypatch.setattr("utils.hf_cache_settings.known_hf_hub_cache_candidates", lambda: [active])
    monkeypatch.setattr("hub.utils.paths.legacy_hf_cache_dir", lambda: tmp_path / "legacy")
    monkeypatch.setattr("hub.utils.paths.hf_default_cache_dir", lambda: tmp_path / "default")
    # macOS tmp_path lives under /private/var, which the deny list refuses.
    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: [])
    _forget_custom_folder_memos(monkeypatch)
    stt_mtmd_sidecar._forget_downloaded_probe()
    folder = run_as(alice, workspace_root) / "models"
    _asr_pair(folder)
    run_as(alice, studio_db.add_scan_folder, str(folder))
    try:
        assert run_as(alice, stt_mtmd_sidecar.is_model_downloaded, _MODEL_ID) is True
        assert run_as(bob, stt_mtmd_sidecar.is_model_downloaded, _MODEL_ID) is False
        assert run_as(bob, stt_mtmd_sidecar._cached_model_paths, _MODEL_ID) is None
    finally:
        stt_mtmd_sidecar._forget_downloaded_probe()


def _record_thread(seen: list, answer):
    def probe(*_args, **_kwargs):
        seen.append(threading.current_thread() is threading.main_thread())
        return answer

    return probe


def test_stt_status_looks_up_downloads_off_the_event_loop(monkeypatch):
    import routes.inference as inference

    on_loop = []
    monkeypatch.setattr(stt_sidecar, "is_model_downloaded", _record_thread(on_loop, False))
    monkeypatch.setattr(stt_mtmd_sidecar, "is_model_downloaded", _record_thread(on_loop, False))
    monkeypatch.setattr(stt_ggml_sidecar, "_cached_model_path", _record_thread(on_loop, None))
    monkeypatch.setattr(inference, "_audio_cpp_runtime_status", lambda: {"available": False})
    monkeypatch.setattr(inference.account_access, "managed_account", lambda: False)
    body = json.loads(asyncio.run(inference.stt_status(model = None, current_subject = "owner")).body)
    assert body["mtmd"]["downloaded_models"] == [] and body["gguf"]["downloaded_models"] == []
    assert on_loop and not any(on_loop)


def test_openai_translations_checks_the_model_off_the_event_loop(monkeypatch):
    import routes.inference as inference
    from fastapi import HTTPException

    on_loop = []
    monkeypatch.setattr(stt_sidecar, "can_translate", _record_thread(on_loop, False))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            inference.openai_audio_translations(
                request = None,
                file = None,
                model = None,
                response_format = "json",
                provider_id = None,
                current_subject = "owner",
            )
        )
    assert exc.value.status_code == 400 and on_loop == [False]


_UD, _Q4 = pup.UPSAMPLER_MODEL_FILES["UD-Q4_K_XL"], pup.UPSAMPLER_MODEL_FILES["Q4_K_M"]


@pytest.fixture
def upsampler(caches, monkeypatch):
    for name in (pup.ENV_MODEL_OVERRIDE, pup.ENV_MMPROJ_OVERRIDE):
        monkeypatch.delenv(name, raising = False)
    return caches


def _upsampler_tree(
    hub: Path,
    model_file: str,
    *,
    mmproj: bool = True,
) -> Path:
    files = {model_file: b"GGUF", **({pup.UPSAMPLER_MMPROJ_FILE: b"GGUF"} if mmproj else {})}
    return _hub_tree(hub, pup.UPSAMPLER_REPO, files)


def test_upsampler_moved_into_a_custom_folder_is_found(upsampler, tmp_path):
    snapshot = _upsampler_tree(tmp_path / "custom", _UD)
    _register(upsampler, tmp_path / "custom")
    assert pup.model_path() == str(snapshot / _UD)
    assert pup.mmproj_path() == str(snapshot / pup.UPSAMPLER_MMPROJ_FILE)
    status = pup.status()
    assert status["downloaded"] is True and status["current_downloaded"] is True
    assert (
        pup._cached_download_paths(pup.UPSAMPLER_ID, hub_cache = upsampler["active"], revision = _SHA)
        is None
    )


def test_upsampler_current_quant_elsewhere_beats_an_older_one_in_the_active_cache(
    upsampler, tmp_path
):
    _upsampler_tree(upsampler["active"], _Q4)
    previous = tmp_path / "previous" / "hub"
    snapshot = _upsampler_tree(previous, _UD)
    upsampler["known"].append(previous)
    assert pup.model_path() == str(snapshot / _UD)
    assert pup.status()["current_downloaded"] is True


def test_upsampler_download_size_counts_only_the_active_cache(upsampler, tmp_path):
    previous = tmp_path / "previous" / "hub"
    _upsampler_tree(previous, _UD, mmproj = False)
    upsampler["known"].append(previous)
    status = pup.status()
    assert status["downloaded"] is True and status["current_downloaded"] is False
    assert status["current_missing_bytes"] == (
        pup.UPSAMPLER_FILE_SIZES[_UD] + pup.UPSAMPLER_FILE_SIZES[pup.UPSAMPLER_MMPROJ_FILE]
    )


def test_upsampler_loose_files_are_not_matched_but_an_override_projector_is_searched(
    upsampler, monkeypatch, tmp_path
):
    """mmproj-F16.gguf is a common projector name, so only a Hub cache counts."""
    loose = tmp_path / "loose"
    loose.mkdir()
    for name in (_UD, pup.UPSAMPLER_MMPROJ_FILE):
        (loose / name).write_bytes(b"GGUF")
    _register(upsampler, loose)
    assert pup.model_path() is None

    model = tmp_path / "local.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setenv(pup.ENV_MODEL_OVERRIDE, str(model))
    snapshot = _upsampler_tree(tmp_path / "custom", _UD)
    _register(upsampler, tmp_path / "custom")
    _forget_custom_folder_memos(monkeypatch)
    assert pup.mmproj_path() == str(snapshot / pup.UPSAMPLER_MMPROJ_FILE)


@pytest.fixture
def segmenter(caches, monkeypatch):
    for name in (diffusion_segment.ENV_PATH_OVERRIDE, diffusion_segment.ENV_VARIANT):
        monkeypatch.delenv(name, raising = False)
    return caches


def _segmenter_tree(hub: Path, variant_id: str) -> Path:
    variant = diffusion_segment.SEGMENTER_VARIANTS[variant_id]
    return _hub_tree(hub, variant.repo, {name: b"{}" for name in variant.files})


def test_segmenter_moved_into_a_custom_folder_is_found(segmenter, tmp_path):
    snapshot = _segmenter_tree(tmp_path / "custom", diffusion_segment.DEFAULT_VARIANT)
    _register(segmenter, tmp_path / "custom")
    assert diffusion_segment.model_dir() == str(snapshot)
    assert (
        diffusion_segment._cached_download_paths(
            diffusion_segment.DEFAULT_VARIANT, hub_cache = segmenter["active"], revision = _SHA
        )
        is None
    )


def test_segmenter_in_a_previous_models_folder_keeps_the_default_variant(segmenter, tmp_path):
    _segmenter_tree(segmenter["active"], "sam3")
    previous = tmp_path / "previous" / "hub"
    snapshot = _segmenter_tree(previous, diffusion_segment.DEFAULT_VARIANT)
    segmenter["known"].append(previous)
    variant, path = diffusion_segment._resolve_active()
    assert variant.id == diffusion_segment.DEFAULT_VARIANT and path == str(snapshot)


@pytest.mark.parametrize("layout", ["previous Models folder", "custom folder", "custom HF_HOME"])
def test_gguf_embedder_in_previous_or_custom_folder_is_found(caches, monkeypatch, tmp_path, layout):
    from core.rag import embed_llama_server
    from core.rag.embed_llama_server import LlamaServerBackend
    from routes import settings
    from utils import embedding_model_settings

    repo = "org/embed-gguf"
    filename = "embed-Q4_K_M.gguf"
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    monkeypatch.setattr(embed_llama_server.config, "embed_gguf_variant", lambda _r: "Q4_K_M")
    monkeypatch.setattr(embedding_model_settings, "get_stored_gguf_files", lambda _m: [filename])

    if layout == "previous Models folder":
        hub = tmp_path / "previous" / "hub"
        caches["known"].append(hub)
    elif layout == "custom folder":
        hub = tmp_path / "custom"
        _register(caches, hub)
    else:
        folder = tmp_path / "custom_home"
        hub = folder / "hub"
        _register(caches, folder)

    snapshot = _hub_tree(hub, repo, {filename: b"GGUF"})
    expected = str(snapshot / filename)
    assert LlamaServerBackend._cached_snapshot_dir(repo) == snapshot
    assert LlamaServerBackend._resolve_cached_gguf(repo) == expected
    assert LlamaServerBackend._planned_family_path("embed", repo) == expected
    assert LlamaServerBackend._is_planned_family("embed", repo, expected) is True
    assert settings._cached_embedding_gguf_files(repo, [filename]) is True


def test_gguf_embedder_case_insensitive_folder_match(caches, monkeypatch, tmp_path):
    from core.rag import embed_llama_server
    from core.rag.embed_llama_server import LlamaServerBackend

    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    monkeypatch.setattr(embed_llama_server.config, "embed_gguf_variant", lambda _r: "Q4_K_M")
    folder = tmp_path / "custom"
    repo_dir = folder / "models--Org--Embed-GGUF"
    snapshot = repo_dir / "snapshots" / _SHA
    snapshot.mkdir(parents = True)
    (snapshot / "embed-Q4_K_M.gguf").write_bytes(b"GGUF")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(_SHA)
    _register(caches, folder)

    assert LlamaServerBackend._cached_snapshot_dir("org/embed-gguf") == snapshot
    assert LlamaServerBackend._resolve_cached_gguf("org/embed-gguf") == str(
        snapshot / "embed-Q4_K_M.gguf"
    )


def test_active_incomplete_or_wrong_variant_embedder_does_not_shadow_other_folder(
    caches, monkeypatch, tmp_path
):
    from core.rag import embed_llama_server
    from core.rag.embed_llama_server import LlamaServerBackend
    from routes import settings
    from utils import embedding_model_settings

    repo = "org/embed-gguf"
    wanted = "embed-Q4_K_M.gguf"
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    monkeypatch.setattr(embed_llama_server.config, "embed_gguf_variant", lambda _r: "Q4_K_M")
    monkeypatch.setattr(embedding_model_settings, "get_stored_gguf_files", lambda _m: [wanted])

    # Active folder has metadata and a different quant only.
    _hub_tree(caches["active"], repo, {"README.md": b"meta", "embed-Q8_0.gguf": b"GGUF"})
    previous = tmp_path / "previous" / "hub"
    snapshot = _hub_tree(previous, repo, {wanted: b"GGUF"})
    caches["known"].append(previous)
    expected = str(snapshot / wanted)

    assert LlamaServerBackend._resolve_cached_gguf(repo, require_variant = True) == expected
    assert LlamaServerBackend._planned_family_path("embed", repo) == expected
    assert LlamaServerBackend._is_planned_family("embed", repo, expected) is True
    assert settings._cached_embedding_gguf_files(repo, [wanted]) is True


def test_location_memos_invalidate_on_cache_view_invalidation(caches, monkeypatch, tmp_path):
    from core.rag import embed_llama_server
    from core.rag.embed_llama_server import LlamaServerBackend

    repo = "org/memo-embed-gguf"
    filename = "embed-Q4_K_M.gguf"
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    monkeypatch.setattr(embed_llama_server.config, "embed_gguf_variant", lambda _r: "Q4_K_M")

    # Populate memos before the second cache folder is known.
    assert LlamaServerBackend._resolve_cached_gguf(repo) is None
    previous = tmp_path / "previous" / "hub"
    snapshot = _hub_tree(previous, repo, {filename: b"GGUF"})
    caches["known"].append(previous)
    hf_cache_settings._invalidate_cache_views()

    assert LlamaServerBackend._resolve_cached_gguf(repo) == str(snapshot / filename)


def test_reranker_in_custom_folder_is_found(caches, monkeypatch, tmp_path):
    from core.rag import reranker

    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    folder = tmp_path / "custom"
    snapshot = _hub_tree(folder / "hub", reranker.RERANK_REPO, {reranker.model_file(): b"GGUF"})
    _register(caches, folder)

    assert reranker._model_path() == str(snapshot / reranker.model_file())
    assert reranker.downloaded() is True


def test_st_embedder_in_previous_folder_and_metadata_active_does_not_shadow(
    caches, monkeypatch, tmp_path
):
    from types import SimpleNamespace
    from utils import utils as backend_utils

    repo = "org/st-embedder"
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising = False)
    monkeypatch.delenv("HF_HUB_CACHE", raising = False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising = False)
    monkeypatch.delenv("HF_HOME", raising = False)
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = caches["active"], cache_home = caches["active"].parent),
    )

    _hub_tree(caches["active"], repo, {"config.json": b"{}"})
    previous = tmp_path / "previous" / "hub"
    snapshot = _hub_tree(previous, repo, {"config.json": b"{}", "model.safetensors": b"ST"})
    caches["known"].append(previous)

    assert backend_utils.cached_st_source(repo) == (repo, snapshot)

    from routes import settings

    monkeypatch.setattr(settings, "_st_backend_available", lambda: True)
    assert settings._safetensors_plan(repo, None) == (repo, ["model.safetensors"])


def test_embedder_search_skips_hung_custom_folder(caches, monkeypatch, tmp_path):
    from core.rag import embed_llama_server
    from core.rag.embed_llama_server import LlamaServerBackend
    from hub.services.models import local_inventory

    repo = "org/hung-safe-embed-gguf"
    filename = "embed-Q4_K_M.gguf"
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    monkeypatch.setattr(embed_llama_server.config, "embed_gguf_variant", lambda _r: "Q4_K_M")
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", _BUDGET_S)
    hung = tmp_path / "hung"
    good = tmp_path / "good"
    snapshot = _hub_tree(good, repo, {filename: b"GGUF"})
    _register(caches, hung)
    _register(caches, good)
    given_up = _record_given_up(monkeypatch)
    real_build = model_cache_search._build_custom_folder_listing

    def _build(path: Path, recursive: bool):
        if path == hung:
            time.sleep(_HANG_S)
        return real_build(path, recursive)

    monkeypatch.setattr(model_cache_search, "_build_custom_folder_listing", _build)
    assert LlamaServerBackend._resolve_cached_gguf(repo) == str(snapshot / filename)
    assert str(hung) in given_up


@pytest.mark.parametrize(
    "bad_ref", ["../outside", "/abs", "a/b", "a\\b", ".", "..", "C:outside", "abc\x00def"]
)
def test_ref_path_traversal_is_rejected(tmp_path, bad_ref):
    from utils import utils as backend_utils

    repo_dir = tmp_path / "models--org--repo"
    (repo_dir / "snapshots").mkdir(parents = True)
    (repo_dir / "outside").mkdir(parents = True)
    (repo_dir / "snapshots" / "a").mkdir()
    (repo_dir / "snapshots" / "a" / "b").mkdir()
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(bad_ref)

    assert model_cache_search.snapshot_in_repo_dir(repo_dir) is None
    assert backend_utils._snapshot_in_repo_dir(repo_dir) is None
    assert (
        list(
            model_cache_search.iter_hub_cache_snapshots(
                tmp_path, "org/repo", folder_name = "../escape"
            )
        )
        == []
    )
    assert (
        list(
            model_cache_search.iter_hub_cache_snapshots(
                tmp_path, "org/repo", folder_name = "models--a\x00b"
            )
        )
        == []
    )


def test_same_cache_root_case_variant_does_not_shadow(caches, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from core.rag import embed_llama_server
    from core.rag.embed_llama_server import LlamaServerBackend
    from utils import utils as backend_utils

    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    monkeypatch.setattr(embed_llama_server.config, "embed_gguf_variant", lambda _r: "Q4_K_M")
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising = False)
    monkeypatch.delenv("HF_HUB_CACHE", raising = False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising = False)
    monkeypatch.delenv("HF_HOME", raising = False)
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = caches["active"], cache_home = caches["active"].parent),
    )

    folder = tmp_path / "custom"
    # Exact-case directory holds only metadata / wrong quant; sibling holds complete weights.
    bad_gguf = folder / "models--org--embed-gguf" / "snapshots" / _SHA
    bad_gguf.mkdir(parents = True)
    (bad_gguf / "embed-Q8_0.gguf").write_bytes(b"GGUF")
    (folder / "models--org--embed-gguf" / "refs").mkdir()
    (folder / "models--org--embed-gguf" / "refs" / "main").write_text(_SHA)

    good_gguf = folder / "models--Org--Embed-GGUF" / "snapshots" / _SHA
    good_gguf.mkdir(parents = True)
    (good_gguf / "embed-Q4_K_M.gguf").write_bytes(b"GGUF")
    (folder / "models--Org--Embed-GGUF" / "refs").mkdir()
    (folder / "models--Org--Embed-GGUF" / "refs" / "main").write_text(_SHA)

    bad_st = folder / "models--org--st-embed" / "snapshots" / _SHA
    bad_st.mkdir(parents = True)
    (bad_st / "config.json").write_text("{}")
    (folder / "models--org--st-embed" / "refs").mkdir()
    (folder / "models--org--st-embed" / "refs" / "main").write_text(_SHA)

    good_st = folder / "models--Org--St-Embed" / "snapshots" / _SHA
    good_st.mkdir(parents = True)
    (good_st / "config.json").write_text("{}")
    (good_st / "model.safetensors").write_bytes(b"ST")
    (folder / "models--Org--St-Embed" / "refs").mkdir()
    (folder / "models--Org--St-Embed" / "refs" / "main").write_text(_SHA)

    _register(caches, folder)
    assert LlamaServerBackend._resolve_cached_gguf("org/embed-gguf") == str(
        good_gguf / "embed-Q4_K_M.gguf"
    )
    assert backend_utils.cached_st_source("org/st-embed") == ("org/st-embed", good_st)


def test_invalidate_index_and_stale_memo_put_gen(caches, monkeypatch, tmp_path):
    from core.inference import local_model_resolver
    from core.rag import embed_llama_server
    from core.rag.embed_llama_server import LlamaServerBackend

    repo = "org/resolver-memo-embed-gguf"
    filename = "embed-Q4_K_M.gguf"
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: caches["active"])
    monkeypatch.setattr(embed_llama_server.config, "embed_gguf_variant", lambda _r: "Q4_K_M")

    # Populate memos while repo is missing.
    assert LlamaServerBackend._resolve_cached_gguf(repo) is None
    stale_gen = model_cache_search._location_gen
    previous = tmp_path / "previous" / "hub"
    snapshot = _hub_tree(previous, repo, {filename: b"GGUF"})
    caches["known"].append(previous)

    local_model_resolver.invalidate_index()
    # A pre-invalidation writer must not restore stale memo rows.
    memo: dict[str, tuple[float, object]] = {}
    model_cache_search._memo_put(memo, "k", "stale", gen = stale_gen)
    assert "k" not in memo
    assert LlamaServerBackend._resolve_cached_gguf(repo) == str(snapshot / filename)
