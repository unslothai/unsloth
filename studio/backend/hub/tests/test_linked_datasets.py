# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A dataset on this computer is used where it is: no copy, no size limit."""

import os
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth import policy
from auth.authentication import get_current_subject
from hub.routes import datasets as routes
from hub.services.datasets import local
from hub.utils import paths as hub_paths
from utils.account_context import AccountContext, run_as
from utils.paths import storage_roots

ALICE = AccountContext("a" * 32, "alice")
ROW = '{"text":"hello"}\n'


@pytest.fixture
def home(monkeypatch, tmp_path):
    home = tmp_path / "home"
    (home / "Downloads").mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr("routes.models._build_browse_allowlist", lambda: [home])
    monkeypatch.setattr(policy, "server_folder_pick_permitted", lambda: True)
    # macOS keeps its temporary folders under /private/var, a folder of the system.
    monkeypatch.setattr("storage.studio_db.is_denied_system_path", lambda path: False)
    return home


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    return TestClient(app)


def _file(
    folder,
    name = "train.jsonl",
    text = ROW,
):
    path = folder / name
    path.write_text(text, encoding = "utf-8")
    return path


def _listed():
    return [
        item for item in local.list_local_datasets_response().datasets if item.source == "linked"
    ]


@pytest.mark.parametrize(
    "resolve", [storage_roots.resolve_dataset_path, hub_paths.resolve_dataset_path]
)
def test_a_linked_file_resolves_and_its_neighbours_do_not(home, client, resolve):
    path = _file(home)
    with pytest.raises(ValueError):
        resolve(str(path))
    answer = client.post("/local/link", json = {"path": str(path)})
    assert answer.status_code == 200, answer.text
    assert Path(answer.json()["stored_path"]).samefile(path)
    assert resolve(str(path)).samefile(path)
    with pytest.raises(ValueError):
        resolve(str(_file(home, "other.jsonl")))
    with pytest.raises(ValueError):
        run_as(ALICE, resolve, str(path))


def test_it_is_listed_once_and_deleting_it_keeps_the_file(home, client):
    path = _file(home)
    for _ in range(2):
        client.post("/local/link", json = {"path": str(path)})
    [item] = _listed()
    assert item.label == "train.jsonl" and Path(item.path).samefile(path)
    assert not run_as(ALICE, local._build_linked_dataset_items)

    path.rename(home / "away.jsonl")
    assert not _listed()
    (home / "away.jsonl").rename(path)

    assert client.request("DELETE", "/local/upload", json = {"id": item.id}).status_code == 200
    assert path.read_text(encoding = "utf-8") == ROW and not _listed()
    assert client.request("DELETE", "/local/upload", json = {"id": item.id}).status_code == 404


def test_a_folder_is_used_with_its_files(home, client):
    folder = home / "rows"
    folder.mkdir()
    assert client.post("/local/link", json = {"path": str(folder)}).status_code == 400
    file = _file(folder)
    assert client.post("/local/link", json = {"path": str(folder)}).status_code == 200
    assert hub_paths.resolve_dataset_path(str(file)).samefile(file)
    assert hub_paths.resolve_dataset_path(str(folder)).samefile(folder)


def test_studios_own_home_cannot_be_linked_as_a_folder(home, client, monkeypatch):
    _file(home)
    monkeypatch.setattr(storage_roots, "studio_root", lambda: home / ".unsloth" / "studio")
    assert client.post("/local/link", json = {"path": str(home)}).status_code == 400


def test_a_dataset_already_in_studio_is_not_linked_again(home, client, monkeypatch):
    uploads = home / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(local, "DATASET_UPLOAD_DIR", uploads)
    assert client.post("/local/link", json = {"path": str(_file(uploads))}).status_code == 200
    assert not _listed()


@pytest.mark.parametrize(
    "name, status", [("notes.pdf", 400), ("empty.jsonl", 400), ("gone.jsonl", 404)]
)
def test_what_cannot_train_is_refused(home, client, name, status):
    if name != "gone.jsonl":
        _file(home, name, "" if name == "empty.jsonl" else "x")
    assert client.post("/local/link", json = {"path": str(home / name)}).status_code == status
    assert not _listed()


def test_a_path_outside_the_places_to_browse_is_refused(home, client, tmp_path):
    outside = _file(tmp_path)
    assert client.post("/local/link", json = {"path": str(outside)}).status_code == 403
    link = home / "link.jsonl"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("no right to make links here")
    assert client.post("/local/link", json = {"path": str(link)}).status_code == 403


@pytest.mark.parametrize(
    "path", ["//server/share/a.jsonl", "\\\\server\\share\\a.jsonl", " ", "a\0.jsonl"]
)
def test_network_and_broken_paths_are_refused_before_the_disk_is_read(home, client, path):
    assert client.post("/local/link", json = {"path": path}).status_code == 400


def test_a_server_others_can_reach_reads_no_path(home, client, monkeypatch):
    monkeypatch.setattr(policy, "server_folder_pick_permitted", lambda: False)
    path = _file(home / "Downloads")
    assert client.post("/local/link", json = {"path": str(path)}).status_code == 403
    found = {"name": path.name, "size": len(ROW), "modified_ms": 1}
    assert client.post("/local/find", json = found).status_code == 403


def test_a_dropped_file_is_found_by_name_size_and_time(home, client):
    path = _file(home / "Downloads")
    stat = path.stat()
    asked = {
        "name": path.name,
        "size": stat.st_size,
        "modified_ms": stat.st_mtime_ns // 1_000_000,
    }
    assert client.post("/local/find", json = asked).json() == {"path": str(path)}
    for change in (
        {"size": 1},
        {"modified_ms": 1},
        {"name": "b.jsonl"},
        {"name": "../train.jsonl"},
    ):
        assert client.post("/local/find", json = {**asked, **change}).json() == {"path": None}


def test_a_dropped_file_is_found_beside_a_linked_one(home, client):
    folder = home / "data" / "deep"
    folder.mkdir(parents = True)
    client.post("/local/link", json = {"path": str(_file(folder, "first.jsonl"))})
    stat = _file(folder, "second.jsonl").stat()
    asked = {"name": "second.jsonl", "size": stat.st_size, "modified_ms": stat.st_mtime_ns // 10**6}
    assert client.post("/local/find", json = asked).json()["path"]


def test_the_desktop_apps_spelling_of_a_windows_path_is_made_plain(monkeypatch, tmp_path):
    path = _file(tmp_path)
    linked = []
    monkeypatch.setattr("storage.studio_db.link_dataset", linked.append)
    monkeypatch.setattr(local, "path_is_same_or_child", lambda *_: False)
    local._link_dataset(Path("\\\\?\\" + str(path)))
    assert linked == [str(path)]


def test_an_unreadable_file_is_a_clear_answer(home, client, monkeypatch):
    path = _file(home)

    def refuse(*_args, **_kwargs):
        raise PermissionError

    monkeypatch.setattr(local, "_link_dataset", refuse)
    answer = client.post("/local/link", json = {"path": str(path)})
    assert answer.status_code == 400 and "could not be read" in answer.json()["detail"]
    with pytest.raises(HTTPException):
        local.add_local_dataset_response(str(path))
