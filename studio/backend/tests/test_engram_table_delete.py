# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from auth.authentication import get_current_subject  # noqa: E402
from core.inference import engram_tables as et  # noqa: E402
from core.inference import model_slots  # noqa: E402
from hub.routes import inventory as inventory_routes  # noqa: E402
from hub.services.models import account_access, cache_inventory, deletion  # noqa: E402
from test_engram_tables import PLE, Q8_0, _gguf  # noqa: E402

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
Q8 = "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
BF16 = "engram/Qwen4-35B-A3B-engram-BF16.gguf_file"
QUANT = [
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
]


def _cache(
    tmp_path: Path,
    files: dict[str, bytes],
    revisions: int = 1,
):
    repo_dir = tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF"
    blobs = repo_dir / "blobs"
    blobs.mkdir(parents = True)
    revs, snaps = [], []
    for name, data in files.items():
        (blobs / f"sha-{abs(hash(name))}").write_bytes(data)
    for r in range(revisions):
        snap = repo_dir / "snapshots" / f"rev{r}"
        entries = []
        for name in files:
            blob = blobs / f"sha-{abs(hash(name))}"
            link = snap / name
            link.parent.mkdir(parents = True, exist_ok = True)
            link.symlink_to(blob)
            entries.append(
                SimpleNamespace(file_name = Path(name).name, file_path = str(link), blob_path = str(blob))
            )
        revs.append(SimpleNamespace(files = entries, snapshot_path = str(snap)))
        snaps.append(snap)
    repo = SimpleNamespace(repo_id = REPO, repo_type = "model", repo_path = repo_dir, revisions = revs)
    return repo, snaps, blobs


@pytest.fixture(autouse = True)
def isolated(monkeypatch):
    monkeypatch.setattr(account_access, "managed_account", lambda: False)
    monkeypatch.setattr(deletion, "resolve_cached_repo_id_case", lambda repo_id, repo_type: repo_id)
    monkeypatch.setattr(cache_inventory, "invalidate_hf_cache_scans", lambda: None)
    monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [])
    monkeypatch.setattr(et, "remembered_listing", lambda repo_id: None)
    monkeypatch.setattr(model_slots, "resident", lambda: [])
    monkeypatch.setattr(model_slots, "filling_model", lambda: None)
    _set_backend(monkeypatch, None)


def _set_backend(monkeypatch, backend):
    idle = SimpleNamespace(is_active = False, is_loaded = False, model_identifier = None)
    monkeypatch.setitem(
        sys.modules,
        "routes.inference",
        SimpleNamespace(get_llama_cpp_backend = lambda: backend or idle),
    )


def _use(monkeypatch, repo):
    monkeypatch.setattr(
        cache_inventory, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo])]
    )


def _delete(precision: str) -> dict:
    return asyncio.run(deletion.delete_engram_table_response(REPO, precision))


def test_deletes_only_that_table(tmp_path, monkeypatch):
    repo, (snap,), blobs = _cache(
        tmp_path, {Q8: b"q" * 100, BF16: b"b" * 200, QUANT[0]: b"m" * 10, QUANT[1]: b"s" * 20}
    )
    _use(monkeypatch, repo)
    result = _delete("q8_0")
    assert result == {
        "status": "deleted",
        "repo_id": REPO,
        "precision": "Q8_0",
        "deleted_bytes": 100,
    }
    assert not (snap / Q8).exists() and not (snap / Q8).is_symlink()
    assert (snap / BF16).read_bytes() == b"b" * 200
    assert all((snap / name).exists() for name in QUANT)
    assert sorted(p.stat().st_size for p in blobs.iterdir()) == [10, 20, 200]


def test_a_blob_another_snapshot_still_links_stays_until_the_last(tmp_path, monkeypatch):
    repo, snaps, blobs = _cache(tmp_path, {Q8: b"q" * 100, QUANT[0]: b"m"}, revisions = 2)
    _use(monkeypatch, repo)
    assert _delete("Q8_0")["deleted_bytes"] == 100
    assert not any((s / Q8).is_symlink() for s in snaps)
    assert sorted(p.stat().st_size for p in blobs.iterdir()) == [1]


def test_a_no_symlink_cache_counts_the_deleted_file(tmp_path, monkeypatch):
    snap = tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots" / "rev0"
    (snap / "engram").mkdir(parents = True)
    (snap / Q8).write_bytes(b"q" * 30)
    entry = SimpleNamespace(
        file_name = Path(Q8).name, file_path = str(snap / Q8), blob_path = str(snap / Q8)
    )
    revision = SimpleNamespace(files = [entry], snapshot_path = str(snap))
    repo = SimpleNamespace(
        repo_id = REPO, repo_type = "model", repo_path = snap.parent.parent, revisions = [revision]
    )
    _use(monkeypatch, repo)
    assert _delete("Q8_0")["deleted_bytes"] == 30
    assert not (snap / Q8).exists()


def test_the_listing_marks_only_a_standalone_copy_deletable(tmp_path, monkeypatch):
    _repo, (snap,), _ = _cache(tmp_path, {Q8: b"q"})
    monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
    assert et.standalone_table_cached(REPO, "q8_0")
    assert not et.standalone_table_cached(REPO, "BF16")


def test_refuses_a_table_a_running_server_reads(tmp_path, monkeypatch):
    repo, (snap,), blobs = _cache(tmp_path, {Q8: b"q" * 100, QUANT[0]: b"m"})
    _use(monkeypatch, repo)
    running = SimpleNamespace(
        is_active = True,
        is_loaded = True,
        model_identifier = "someone/Other-GGUF",
        _engram_precision = None,
        _launched_argv = ["llama-server", "-m", str(snap / QUANT[0]), "--ple", str(snap / Q8)],
    )
    _set_backend(monkeypatch, running)
    with pytest.raises(HTTPException) as err:
        _delete("Q8_0")
    assert err.value.status_code == 409
    assert (snap / Q8).read_bytes() == b"q" * 100


@pytest.mark.parametrize(
    "argv",
    [
        lambda q8, other: ["--shard", str(q8)],
        lambda q8, other: [f"--shard={other},{q8}"],
        lambda q8, other: ["--ple", f"{other},{q8}"],
    ],
)
def test_refuses_a_table_passed_by_any_shard_form(tmp_path, monkeypatch, argv):
    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q", QUANT[0]: b"m"})
    _use(monkeypatch, repo)
    running = SimpleNamespace(
        is_active = True,
        is_loaded = True,
        model_identifier = "/models/custom.gguf",
        _engram_precision = None,
        _launched_argv = ["llama-server", *argv(snap / Q8, snap / QUANT[0])],
    )
    _set_backend(monkeypatch, running)
    with pytest.raises(HTTPException) as err:
        _delete("Q8_0")
    assert err.value.status_code == 409
    assert (snap / Q8).exists()


def test_refuses_while_a_load_of_this_repo_resolves_the_table(tmp_path, monkeypatch):
    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q"})
    _use(monkeypatch, repo)
    loading = SimpleNamespace(
        is_active = True,
        is_loaded = False,
        model_identifier = REPO,
        _engram_precision = "Q8_0",
        _launched_argv = None,
    )
    _set_backend(monkeypatch, loading)
    with pytest.raises(HTTPException) as err:
        _delete("Q8_0")
    assert err.value.status_code == 409
    assert (snap / Q8).exists()


def test_refuses_while_a_primary_load_of_this_repo_is_in_flight(tmp_path, monkeypatch):
    from core.inference.llama_cpp import gguf_load_in_flight

    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q"})
    _use(monkeypatch, repo)
    with gguf_load_in_flight(REPO.lower()):
        with pytest.raises(HTTPException) as err:
            _delete("Q8_0")
    assert err.value.status_code == 409
    assert (snap / Q8).exists()
    assert _delete("Q8_0")["status"] == "deleted"


def test_the_load_marker_covers_a_cached_snapshot_path():
    from core.inference import llama_cpp

    seen = []
    marked = llama_cpp._with_gguf_load_marker(
        lambda self, intent, load_cancel_event = None: seen.append(
            llama_cpp.gguf_repo_load_in_flight(REPO)
        )
    )
    path = "/c/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc/" + QUANT[0]
    marked(None, llama_cpp.GgufLoadIntent(gguf_path = path, model_identifier = path))
    assert seen == [True]
    assert not llama_cpp.gguf_repo_load_in_flight(REPO)


def test_refuses_while_a_cached_path_load_of_this_repo_is_in_flight(tmp_path, monkeypatch):
    from core.inference import llama_cpp

    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q"})
    _use(monkeypatch, repo)
    with llama_cpp._cached_path_load_in_flight(llama_cpp.hf_cache_repo_id(str(snap / QUANT[0]))):
        assert not llama_cpp.hf_gguf_load_in_flight(REPO)
        with pytest.raises(HTTPException) as err:
            _delete("Q8_0")
    assert err.value.status_code == 409
    assert _delete("Q8_0")["status"] == "deleted"


def test_a_server_on_another_table_does_not_block(tmp_path, monkeypatch):
    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q", BF16: b"b"})
    _use(monkeypatch, repo)
    running = SimpleNamespace(
        is_active = True,
        is_loaded = True,
        model_identifier = REPO,
        _engram_precision = "BF16",
        _launched_argv = ["llama-server", "--ple", str(snap / BF16)],
    )
    _set_backend(monkeypatch, running)
    assert _delete("Q8_0")["status"] == "deleted"
    assert (snap / BF16).exists()


def test_refuses_a_table_that_is_only_a_quants_shard(tmp_path, monkeypatch):
    table = _gguf([(PLE, [16, 16], Q8_0)])
    repo, (snap,), _ = _cache(tmp_path, {QUANT[0]: b"m", QUANT[1]: table})
    _use(monkeypatch, repo)
    monkeypatch.setattr(et, "repo_snapshots", lambda repo_id: [snap])
    with pytest.raises(HTTPException) as err:
        _delete("Q8_0")
    assert err.value.status_code == 409
    assert "built into a quant" in err.value.detail
    assert (snap / QUANT[1]).read_bytes() == table


def test_unknown_precision_is_404(tmp_path, monkeypatch):
    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q"})
    _use(monkeypatch, repo)
    with pytest.raises(HTTPException) as err:
        _delete("Q5_1")
    assert err.value.status_code == 404
    assert (snap / Q8).exists()


@pytest.mark.parametrize("precision", ["", "../Q8_0", "Q8 0"])
def test_a_malformed_precision_is_400(precision):
    with pytest.raises(HTTPException) as err:
        _delete(precision)
    assert err.value.status_code == 400


def test_refuses_while_a_download_holds_the_repo(tmp_path, monkeypatch):
    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q"})
    _use(monkeypatch, repo)
    monkeypatch.setattr(deletion.downloads.registry, "begin_delete", lambda repo_id, variant: False)
    with pytest.raises(HTTPException) as err:
        _delete("Q8_0")
    assert err.value.status_code == 400
    assert (snap / Q8).exists()


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(inventory_routes.router, prefix = "/api/hub")
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    return TestClient(app, raise_server_exceptions = False)


def test_route_deletes_for_the_owner(tmp_path, monkeypatch):
    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q" * 7})
    _use(monkeypatch, repo)
    answer = _client().request(
        "DELETE", "/api/hub/engram-table", json = {"repo_id": REPO, "precision": "Q8_0"}
    )
    assert answer.status_code == 200
    assert answer.json() == {
        "status": "deleted",
        "repo_id": REPO,
        "precision": "Q8_0",
        "deleted_bytes": 7,
    }


def test_route_refuses_a_managed_account(tmp_path, monkeypatch):
    repo, (snap,), _ = _cache(tmp_path, {Q8: b"q"})
    _use(monkeypatch, repo)
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    answer = _client().request(
        "DELETE", "/api/hub/engram-table", json = {"repo_id": REPO, "precision": "Q8_0"}
    )
    assert answer.status_code == 403
    assert (snap / Q8).exists()
