# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Portable builds: everything stays in the folder, and an update never touches the running build."""

import ast
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import sys
import tarfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from utils import portable, portable_update
from utils.portable_update import UpdateError

ASSET = "unsloth-portable-{version}-linux-x64-vulkan.tar.gz"


def marker(version = "0.1.1", target = "linux-x64-vulkan"):
    return json.dumps({"version": version, "target": target, "asset": ASSET, "repo": "o/r"})


def add_build(root, name, **values):
    app = root / "app" / name
    app.mkdir(parents = True)
    (app / "portable.json").write_text(marker(**values), encoding = "utf-8")
    return app


@pytest.fixture
def build(tmp_path, monkeypatch):
    monkeypatch.delenv(portable.DATA_ENV, raising = False)
    root = tmp_path / "unsloth-portable"
    found = portable.read_build(add_build(root, "0.1.1-vulkan"))
    (root / "app" / "current.txt").write_text("0.1.1-vulkan\n")
    monkeypatch.setattr(portable, "portable_build", lambda: found)
    # The staged build of these tests has no Python in it.
    monkeypatch.setattr(portable_update, "_self_test", lambda *_: None)
    return found


def tar(
    path,
    members,
    link = None,
):
    with tarfile.open(path, "w:gz") as archive:
        for name, text in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            archive.addfile(info, io.BytesIO(text.encode()))
        if link:
            info = tarfile.TarInfo(link[0])
            info.type, info.linkname = link[1:]
            archive.addfile(info)
    return path


def newer(
    path,
    name = "0.1.2-vulkan",
    **values,
):
    values = {"version": "0.1.2", **values}
    top = "unsloth-portable"
    return tar(
        path,
        {
            f"{top}/app/current.txt": name,
            f"{top}/README.txt": "new",
            f"{top}/app/{name}/portable.json": marker(**values),
            f"{top}/app/{name}/python/file": "x",
        },
    )


def test_a_normal_install_is_not_portable():
    assert portable.portable_build() is None
    assert not portable.is_portable()


def test_the_module_needs_only_the_standard_library():
    # run.py and main.py import it before they prepare the imports of torch.
    roots = set()
    for node in ast.walk(ast.parse(Path(portable.__file__).read_text(encoding = "utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    assert roots <= sys.stdlib_module_names


def test_every_path_is_inside_the_folder(build):
    env = {
        "HF_HOME": "/elsewhere", "UNSLOTH_HOME": "/elsewhere", "PYTHONPATH": "/elsewhere",
        "LLAMA_SERVER_PATH": "/elsewhere", "HF_TOKEN": "kept",
    }  # fmt: skip
    portable.activate(env)
    assert "/elsewhere" not in env.values()
    assert env["HF_TOKEN"] == "kept"
    paths = [value for value in env.values() if Path(value).is_absolute()]
    assert paths and all(Path(value).is_relative_to(build.root) for value in paths)
    # A child process keeps what this one set for it.
    env["UNSLOTH_LLAMA_CPP_PATH"] = "/other"
    portable.activate(env)
    assert env["UNSLOTH_LLAMA_CPP_PATH"] == "/other"


def test_an_unpacked_newer_archive_can_go_back(build, monkeypatch):
    build.data.mkdir()
    portable.prepare_data()
    fresh = portable.read_build(add_build(build.root, "0.1.2-vulkan", version = "0.1.2"))
    monkeypatch.setattr(portable, "portable_build", lambda: fresh)
    portable.prepare_data()
    assert portable.previous_name(fresh) == "0.1.1-vulkan"


def real_databases(build):
    """studio.db, rag.db and the file history as this version creates them."""
    from core.inference import file_history
    from storage import rag_db, studio_db

    studio = build.data / "studio"
    for path in (studio / "rag", studio / "file_history"):
        path.mkdir(parents = True)
    conn = sqlite3.connect(studio / "studio.db")
    conn.row_factory = sqlite3.Row
    studio_db._ensure_schema(conn)
    conn.commit()
    rag = sqlite3.connect(studio / "rag" / "rag.db")
    rag.row_factory = sqlite3.Row
    rag_db._ensure_schema(rag)
    rag.commit()
    history = sqlite3.connect(studio / "file_history" / "index.sqlite")
    history.executescript(file_history._SCHEMA)
    history.commit()
    return conn, rag, history


def move(build, target, monkeypatch):
    build.root.rename(target)
    after = portable.read_build(target / "app" / build.app.name)
    monkeypatch.setattr(portable, "portable_build", lambda: after)
    return after


def test_a_moved_folder_updates_paths_and_leaves_what_the_user_wrote(build, tmp_path, monkeypatch):
    from storage import studio_db

    conn, rag, history = real_databases(build)
    portable.prepare_data()
    for folder in ("pics", "copies", "data/projects/a"):
        (build.root / folder).mkdir(parents = True)
    (build.data / "m.gguf").touch()
    old, new = str(build.root), str(tmp_path / "moved ü")
    # The same content for each place, with the texts a user could write about it.
    texts = [
        f"{old} is where I keep them",
        f"{old}/data: my files",
        f"{old}/data\n{old}",
        f"{old}-b",
    ]

    def settings(root):
        model = f"{root}/data/m.gguf"
        return {
            "backup": {"folder": f"{root}/copies", "folder_mount": None},
            "library.locations": {"images": {"path": f"{root}/pics", "mount": None}},
            "model_picker_pinned": [f"{model}::Q4_K_M", "unsloth/a::Q4_K_M"],
            "a setting added later": {f"{model}:q4_k_m": {"draft_model": model}},
            "texts": texts,
            # Compare chats find a preset by its name.
            "presets": [{"name": old, "params": {"systemPrompt": f"{old}/data"}}],
        }

    def chat(root):
        model = f"{root}/data/m.gguf"
        return {"systemPrompt": old, "compare": {"preset": old, "model": model}}

    before = settings(old)
    before["backup"]["folder_mount"] = before["library.locations"]["images"]["mount"] = "/media/usb"
    # A chat that starts with only a path has it as its title.
    titles = [*texts, f"{old}/data"]
    message = json.dumps([{"type": "text", "text": f"{old}/data"}])
    with conn, rag, history:
        conn.executemany(
            "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, '')",
            [(key, json.dumps(value)) for key, value in before.items()],
        )
        conn.execute("INSERT INTO scan_folders (path, created_at) VALUES (?, '')", (old,))
        conn.executemany(
            "INSERT INTO chat_threads (id, title, model_type, model_id, settings_json, created_at) "
            "VALUES (?, ?, 'model1', ?, ?, 0)",
            [
                (str(i), text, f"{old}/data/m.gguf", json.dumps(chat(old)))
                for i, text in enumerate(titles)
            ],
        )
        conn.execute(
            "INSERT INTO prompt_entries (id, name, text, created_at, updated_at) "
            "VALUES ('p', ?, ?, 0, 0)",
            (old, old),
        )
        conn.execute(
            "INSERT INTO chat_messages (id, thread_id, role, content_json, created_at) "
            "VALUES ('m', '0', 'user', ?, 0)",
            (message,),
        )
        folders = [
            studio_db._folder_entry(f"{old}/{name}", None, None) for name in ("copies", "pics")
        ]
        conn.execute(
            "INSERT INTO chat_projects (id, name, created_at, updated_at, working_folder, working_folders) "
            "VALUES ('w', '', 0, 1, ?, ?)",
            (f"{old}/pics", json.dumps(folders)),
        )
        rag.execute(
            "INSERT INTO documents (id, scope, filename, sha256, created_at, stored_path) "
            "VALUES ('d', '', '', '', '', ?)",
            (f"{old}/pics",),
        )
        rag.execute(
            "INSERT INTO chunks (id, document_id, scope, chunk_index, text) "
            "VALUES ('c', 'd', '', 0, ?)",
            (old,),
        )
        history.execute("INSERT INTO workdirs (workdir) VALUES (?)", (f"{old}/data/projects/a",))
    for database in (conn, rag, history):
        database.close()

    after = move(build, Path(new), monkeypatch)
    portable.prepare_data()

    def read(name, sql):
        conn = sqlite3.connect(after.data / "studio" / name)
        rows = conn.execute(sql).fetchall()
        conn.close()
        return rows

    stored = dict(read("studio.db", "SELECT key, value_json FROM app_settings"))
    assert {key: json.loads(stored[key]) for key in before} == settings(new)
    assert read("studio.db", "SELECT path FROM scan_folders") == [(new,)]
    threads = read("studio.db", "SELECT title, model_id FROM chat_threads ORDER BY id")
    assert threads == [(text, f"{new}/data/m.gguf") for text in titles]
    for (chat_settings,) in read("studio.db", "SELECT settings_json FROM chat_threads"):
        assert json.loads(chat_settings) == chat(new)
    assert read("studio.db", "SELECT name, text FROM prompt_entries") == [(old, old)]
    assert read("rag/rag.db", "SELECT text FROM chunks") == [(old,)]
    assert read("studio.db", "SELECT content_json FROM chat_messages") == [(message,)]
    with sqlite3.connect(after.data / "studio" / "studio.db") as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM chat_projects WHERE id = 'w'").fetchone()
    conn.close()
    project = studio_db._chat_project_from_row(row)
    chosen = [folder["workingFolder"] for folder in project["folders"]]
    assert (chosen, project["folder"]) == ([f"{new}/copies", f"{new}/pics"], 1)
    assert read("rag/rag.db", "SELECT stored_path FROM documents") == [(f"{new}/pics",)]
    moved = read("file_history/index.sqlite", "SELECT workdir FROM workdirs")
    assert moved == [(f"{new}/data/projects/a",)]


@pytest.mark.parametrize(
    "old, new, value, expected",
    [
        ("/old/U", "/new/U", "/old/U", "/new/U"),
        ("/old/U", "/new/U", "/old/U-models/m", "/old/U-models/m"),
        ("/old/U", "/new/U", "/old/U\\m", "/old/U\\m"),
        ("D:\\U", "E:\\AI\\U", "D:\\U\\data", "E:\\AI\\U\\data"),
        ("D:\\U", "E:\\AI\\U", "D:/U/data", "E:/AI/U/data"),
        ("D:\\U", "E:\\AI\\U", "D:\\U models", "D:\\U models"),
        ("E:\\", "F:\\", "E:\\data", "F:\\data"),
        ("E:\\AI\\U", "F:\\AI\\U", "e:/ai/u/m.gguf:q4_k_m", "F:/AI/U/m.gguf:q4_k_m"),
    ],
)
def test_only_the_folder_itself_moves(old, new, value, expected):
    assert portable._moved(value, old, new) == expected


def test_a_move_is_tried_again_and_a_damaged_database_is_skipped(
    build, tmp_path, monkeypatch, capsys
):
    account = build.data / "studio" / "accounts" / "a1"
    account.mkdir(parents = True)
    (build.data / "studio" / "studio.db").write_bytes(b"damaged" * 1000)
    with sqlite3.connect(account / "studio.db") as conn:
        conn.execute("CREATE TABLE scan_folders (path)")
        conn.execute("INSERT INTO scan_folders VALUES (?)", (str(build.root),))
    conn.close()
    portable.prepare_data()
    after = move(build, tmp_path / "moved", monkeypatch)
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda path: connect(path, timeout = 0))

    busy = connect(after.data / "studio" / "accounts" / "a1" / "studio.db")
    busy.execute("BEGIN IMMEDIATE")
    with pytest.raises(SystemExit, match = "locked"):
        portable.prepare_data()
    busy.rollback()
    portable.prepare_data()
    assert busy.execute("SELECT path FROM scan_folders").fetchall() == [(str(after.root),)]
    busy.close()
    assert "Could not update the paths in" in capsys.readouterr().err


def test_the_saved_folders_of_the_desktop_app_follow_a_copy(build, tmp_path, monkeypatch):
    kept, outside = build.data / "kept é", tmp_path / "outside"
    kept.mkdir(parents = True)
    portable.prepare_data()
    outside.mkdir()
    (kept / "a.pdf").write_text("a")
    desktop = build.data / "desktop"
    desktop.mkdir(exist_ok = True)

    def saved(folder, elsewhere):
        return {
            "browser-download-folder.json": {"path": str(folder)},
            "browser-downloads.json": [
                {"id": "a" * 32, "path": str(folder / "a.pdf")},
                {"id": "b" * 32, "path": str(elsewhere / "b.pdf")},
            ],
        }

    for name, value in saved(kept, outside).items():
        (desktop / name).write_text(json.dumps(value), encoding = "utf-8")
    (desktop / "last-save-dir.txt").write_text(str(kept), encoding = "utf-8")

    copied = tmp_path / "copy"
    shutil.copytree(build.root, copied)
    after = portable.read_build(copied / "app" / build.app.name)
    monkeypatch.setattr(portable, "portable_build", lambda: after)
    portable.prepare_data()
    for name, value in saved(after.data / "kept é", outside).items():
        assert json.loads((after.data / "desktop" / name).read_text(encoding = "utf-8")) == value
    last = (after.data / "desktop" / "last-save-dir.txt").read_text(encoding = "utf-8")
    assert last == str(after.data / "kept é")


@pytest.mark.skipif(
    not hasattr(sqlite3.Connection, "enable_load_extension"),
    reason = "this Python cannot load sqlite-vec",
)
@pytest.mark.parametrize("same_path", [False, True])
def test_a_copy_keeps_its_chosen_folders(build, tmp_path, monkeypatch, same_path):
    """A copy has new inodes, as after a move to another disk or computer."""
    from core.rag import folder_sync
    from storage import studio_db

    conn, rag, history = real_databases(build)
    portable.prepare_data()
    folders = [build.root / "a", build.root / "b"]
    entries = []
    for folder in folders:
        folder.mkdir()
        found = folder.stat()
        path, saved = str(folder), (found.st_dev, found.st_ino)
        identity, stable = studio_db._working_folder_identities(path, saved)
        entries.append(studio_db._folder_entry(path, identity, stable))
    replaced = {**entries[1], "workingFolderIdentity": "1:1", "workingFolderStableIdentity": "x"}
    with conn, rag:
        conn.execute(
            "INSERT INTO chat_projects (id, name, created_at, updated_at, working_folder, "
            "working_folder_identity, working_folder_stable_identity, working_folders) "
            "VALUES ('w', '', 0, 1, ?, ?, ?, ?)",
            (path, identity, stable, json.dumps([replaced, *entries])),
        )
        rag.execute(
            "INSERT INTO linked_folders (id, scope_type, scope_id, scope, path, name, root_device, "
            "root_inode, root_stable_identity, created_at, updated_at) "
            "VALUES ('l', '', '', '', ?, '', ?, ?, ?, '', '')",
            (path, *folder_sync._store_identity(saved), folder_sync._stable_identity(path, saved)),
        )
    for database in (conn, rag, history):
        database.close()

    copied = tmp_path / "copy"
    shutil.copytree(build.root, copied)
    if same_path:
        build.root.rename(tmp_path / "original")
        copied = copied.rename(build.root)
    after = portable.read_build(copied / "app" / build.app.name)
    monkeypatch.setattr(portable, "portable_build", lambda: after)
    portable.prepare_data()

    def row(name, table):
        conn = sqlite3.connect(after.data / "studio" / name)
        conn.row_factory = sqlite3.Row
        found = conn.execute(f"SELECT * FROM {table}").fetchone()
        conn.close()
        return found

    project = studio_db._chat_project_from_row(row("studio.db", "chat_projects"))
    assert project["folder"] == 2
    states = [studio_db._working_folder_state(folder)[0] for folder in project["folders"]]
    assert states == ["replaced", "ok", "ok"]
    assert studio_db._working_folder_state(project) == ("ok", str(copied / "b"))
    found = (copied / "b").stat()
    linked = dict(row("rag/rag.db", "linked_folders"))
    assert folder_sync._current_root_identity(linked) == (found.st_dev, found.st_ino)


def test_a_copy_does_not_take_the_servers_of_the_original_for_its_own(build, tmp_path, monkeypatch):
    studio = build.data / "studio"
    studio.mkdir(parents = True)
    portable.prepare_data()
    records = ("studio.pid", "studio-8888-42.pid", "studio-starting-42.marker")
    for name in records:
        (studio / name).write_text("42")

    def left(root):
        after = portable.read_build(root / "app" / build.app.name)
        monkeypatch.setattr(portable, "portable_build", lambda: after)
        portable.activate({})
        return sorted(path.name for path in (root / "data" / "studio").glob("studio*"))

    shutil.copytree(build.root, tmp_path / "copy")
    assert left(tmp_path / "copy") == []
    assert left(build.root) == sorted(records)
    build.root.rename(tmp_path / "moved")
    assert left(tmp_path / "moved") == sorted(records)


def test_clearing_caches_stays_in_the_folder(build, tmp_path, monkeypatch):
    from utils import cache_inventory

    home = tmp_path / "home"
    npm, bun = home / ".npm" / "_cacache", home / ".bun" / "install" / "cache"
    inside = build.data / "cache" / "npm" / "_cacache"
    for folder in (npm, bun, inside):
        folder.mkdir(parents = True)
        (folder / "file").write_text("x")
    monkeypatch.setattr(cache_inventory, "_home", lambda: home)
    monkeypatch.setattr(cache_inventory, "_training_refusal", lambda _key: None)
    monkeypatch.delenv("BUN_INSTALL_CACHE_DIR", raising = False)
    monkeypatch.setenv("npm_config_cache", str(home / ".npm"))
    cache_inventory.purge_cache("bun")
    cache_inventory.purge_cache("npm")
    assert (npm / "file").exists() and (bun / "file").exists()
    monkeypatch.setenv("npm_config_cache", portable.environment(build)["npm_config_cache"])
    cache_inventory.purge_cache("npm")
    assert not (inside / "file").exists()


def test_only_older_builds_are_removed(build):
    for name in ("0.0.8-vulkan", "0.0.9-vulkan", "0.1.2-vulkan"):
        add_build(build.root, name)
    (build.versions / "notes").mkdir()
    (build.versions / "previous.txt").write_text("0.0.9-vulkan")
    (build.versions / "current.txt").write_text("0.1.2-vulkan")
    portable._remove_old_builds(build)
    left = {entry.name for entry in build.versions.iterdir() if entry.is_dir()}
    # The running, the selected and the previous build, and a folder that is not a build.
    assert left == {"0.1.1-vulkan", "0.1.2-vulkan", "0.0.9-vulkan", "notes"}


def test_an_update_keeps_the_old_build_and_the_data(build, tmp_path):
    (build.data / "studio").mkdir(parents = True)
    (build.data / "studio" / "chat").write_text("kept")
    installed = portable_update.install(newer(tmp_path / "new.tar.gz"))
    assert installed.version == "0.1.2"
    assert portable.current_name(build) == "0.1.2-vulkan"
    assert (build.app / "portable.json").is_file()
    assert (build.data / "studio" / "chat").read_text() == "kept"
    assert not (build.versions / portable_update.STAGING).exists()
    assert not (build.root / "README.txt").exists()
    assert portable_update.roll_back() == "0.1.1-vulkan"
    assert portable.current_name(build) == "0.1.1-vulkan"


def test_a_disk_image_installs(build, tmp_path, monkeypatch):
    build_folder = tmp_path / "image" / "unsloth-portable" / "app" / "0.1.2-vulkan"
    (build_folder / "python").mkdir(parents = True)
    (build_folder / "portable.json").write_text(marker("0.1.2"))
    (build_folder / "python" / "python3").symlink_to("python3.13")

    @contextmanager
    def mounted(image, point):
        assert image.name == "new.dmg"
        shutil.copytree(tmp_path / "image", point, symlinks = True)
        yield
        shutil.rmtree(point)
        point.mkdir()

    monkeypatch.setattr(portable_update, "_mounted", mounted)
    assert portable_update.install(tmp_path / "new.dmg").version == "0.1.2"
    assert os.readlink(build.versions / "0.1.2-vulkan" / "python" / "python3") == "python3.13"
    assert {path.name for path in build.versions.iterdir() if path.is_dir()} == {
        "0.1.1-vulkan",
        "0.1.2-vulkan",
    }


def test_a_zip_archive_installs(build, tmp_path):
    archive = tmp_path / "new.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr("unsloth-portable/app/0.1.2-vulkan/portable.json", marker("0.1.2"))
    assert portable_update.install(archive).version == "0.1.2"


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda p: p.write_bytes(b"not an archive"), "damaged"),
        (lambda p: p.write_bytes(newer(p).read_bytes()[:-40]), "damaged"),
        (lambda p: tar(p, {"other/file": "x"}), "not an Unsloth portable archive"),
        (lambda p: newer(p, target = "windows-x64-vulkan"), "is for windows-x64-vulkan"),
        (lambda p: newer(p, name = "0.1.1-vulkan"), "already installed"),
        (lambda p: tar(p, {"unsloth-portable/app/0.1.2/../../../x": "x"}), "unsafe path"),
        (lambda p: tar(p, {"/unsloth-portable/app/0.1.2/x": "x"}), "unsafe path"),
        (
            lambda p: tar(p, {}, ("t/app/b/x", tarfile.LNKTYPE, "t/app/b/y")),
            "hard link",
        ),
        (lambda p: tar(p, {}, ("t/app/b/x", tarfile.SYMTYPE, "/etc")), "damaged"),
    ],
)
def test_a_bad_archive_changes_nothing(build, tmp_path, make, message):
    archive = tmp_path / "bad.tar.gz"
    make(archive)
    with pytest.raises(UpdateError, match = message):
        portable_update.install(archive)
    assert sorted(entry.name for entry in build.versions.iterdir()) == [
        "0.1.1-vulkan",
        "current.txt",
    ]
    assert portable.current_name(build) == "0.1.1-vulkan"


def test_a_new_build_that_does_not_start_is_not_selected(build, tmp_path, monkeypatch):
    def fail(*_):
        raise UpdateError("does not start")

    monkeypatch.setattr(portable_update, "_self_test", fail)
    with pytest.raises(UpdateError, match = "does not start"):
        portable_update.install(newer(tmp_path / "new.tar.gz"))
    assert portable.current_name(build) == "0.1.1-vulkan"
    assert not (build.versions / "0.1.2-vulkan").exists()


def test_one_update_at_a_time(build, tmp_path):
    with portable.update_lock(build) as locked:
        assert locked
        with pytest.raises(UpdateError, match = "already running"):
            portable_update.install(newer(tmp_path / "new.tar.gz"))


def release(
    version,
    name = None,
    digest = "sha256:ab",
    **values,
):
    name = name or ASSET.replace("{version}", version)
    asset = {
        "name": name,
        "digest": digest,
        "size": 1,
        "browser_download_url": f"https://x/{version}",
    }
    return {"tag_name": f"v{version}", "assets": [asset], **values}


def test_the_newest_release_with_this_archive_is_found(build):
    releases = [
        release("0.1.9", draft = True),
        release("0.1.8", name = "Unsloth-Desktop-Windows.exe"),
        release("0.1.7", digest = ""),
        release("0.1.11-beta") | {"prerelease": True},
        release("0.1.10-beta"),
        release("0.1.6"),
        {"tag_name": "nightly"},
    ]
    assert portable_update.find_release(build, releases)["version"] == "0.1.10-beta"
    assert portable_update.find_release(build, {"message": "rate limit"}) is None
    assert portable_update.is_newer("0.1.10-beta", "0.1.9-beta")
    assert portable_update.is_newer("0.1.9", "0.1.9-beta")
    assert portable_update.is_newer("0.1.9-beta.10", "0.1.9-beta.9")
    assert portable_update.is_newer("0.1.9-beta.1", "0.1.9-beta")
    assert not portable_update.is_newer("0.1.9-beta", "0.1.9-beta")


def test_a_cut_download_continues_and_a_wrong_file_is_deleted(tmp_path, monkeypatch):
    content = b"0123456789"
    asked = []

    class Response(io.BytesIO):
        status = 206

    def serve(url, headers = None):
        asked.append(headers)
        start = int((headers or {}).get("Range", "bytes=0-")[6:-1])
        return Response(content[start:4] if len(asked) == 1 else content[start:])

    monkeypatch.setattr(portable_update, "_open", serve)
    wanted = {"name": "a", "url": "u", "size": 10, "sha256": hashlib.sha256(content).hexdigest()}
    with pytest.raises(UpdateError, match = "interrupted"):
        portable_update._download(wanted, tmp_path / "d", lambda *_: None)
    path = portable_update._download(wanted, tmp_path / "d", lambda *_: None)
    assert path.read_bytes() == content
    assert asked == [{}, {"Range": "bytes=4-"}]
    with pytest.raises(UpdateError, match = "damaged"):
        portable_update._download(wanted | {"sha256": "0"}, tmp_path / "d", lambda *_: None)
    assert not path.exists()


def test_the_update_check_works_with_the_certificates_of_the_computer(monkeypatch):
    """The desktop app turns on utils.native_tls, whose context has no cert_store_stats()."""

    class Context:
        def cert_store_stats(self):
            raise NotImplementedError

    context = Context()
    monkeypatch.setattr(portable_update.ssl, "create_default_context", lambda: context)
    assert portable_update._ssl_context() is context


def test_a_broken_console_does_not_stop_the_shutdown():
    """The window that read the server's output was killed."""
    from utils import parent_watchdog

    class Log:
        def info(self, *_):
            raise BrokenPipeError

        warning = info

    called = []
    old, parent_watchdog.logger = parent_watchdog.logger, Log()
    try:
        parent_watchdog._fire(lambda: called.append(True))
    finally:
        parent_watchdog.logger = old
    assert called == [True]


@pytest.mark.parametrize(
    "system, whole_folder", [("darwin", False), ("linux", True), ("win32", True)]
)
def test_the_repair_advice_keeps_the_chats(monkeypatch, capsys, system, whole_folder):
    """Finder replaces a folder instead of adding to it, and the chats with it."""
    typer = pytest.importorskip("typer")
    from unsloth_cli.commands import studio

    monkeypatch.setattr(studio, "_is_portable", lambda: True)
    monkeypatch.setattr(studio.sys, "platform", system)
    with pytest.raises(typer.Exit):
        studio._refuse_in_portable("unsloth studio setup")
    advice = capsys.readouterr().err
    assert ("over this folder" in advice) is whole_folder
    assert ("replace only the app folder" in advice) is not whole_folder


def test_missing_pytorch_names_the_normal_install(monkeypatch):
    """A portable build has no installer to run again, and cannot become a full install."""
    from core.inference import torch_free
    from utils.hardware import hardware

    def texts():
        spec = importlib.util.spec_from_file_location("torch_free_copy", torch_free.__file__)
        copy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copy)
        return [
            hardware.chat_only_permission_hint("no_torch", None) or "",
            torch_free.torch_required_for("Video generation"),
            copy.TORCH_REQUIRED_MSG,
            copy.TORCH_REQUIRED_NO_GGUF_MSG,
        ]

    monkeypatch.setattr(portable, "is_portable", lambda: False)
    assert not any("normal Unsloth install" in text for text in texts())
    monkeypatch.setattr(portable, "is_portable", lambda: True)
    for text in texts():
        assert "normal Unsloth install" in text and "full install" not in text


@pytest.mark.parametrize("owner, renewed", [(None, True), ("tauri", False)])
def test_a_copied_folder_does_not_keep_the_install_id(build, tmp_path, monkeypatch, owner, renewed):
    """With the same one, the desktop app of the original would open the server of the copy."""
    if owner:
        # The desktop app renews it before it starts the server, and expects its own value back.
        monkeypatch.setenv("UNSLOTH_STUDIO_DESKTOP_OWNER_KIND", owner)
    else:
        monkeypatch.delenv("UNSLOTH_STUDIO_DESKTOP_OWNER_KIND", raising = False)
    install_id = "studio/share/studio_install_id"
    (build.data / install_id).parent.mkdir(parents = True)
    portable.prepare_data()
    (build.data / install_id).write_text("a" * 64)
    shutil.copytree(build.root, tmp_path / "copy")
    portable.prepare_data()
    assert (build.data / install_id).read_text() == "a" * 64

    copy = portable.read_build(tmp_path / "copy" / "app" / build.app.name)
    monkeypatch.setattr(portable, "portable_build", lambda: copy)
    portable.prepare_data()
    found = (copy.data / install_id).read_text().strip()
    assert len(found) == 64 and (found != "a" * 64) == renewed
    portable.prepare_data()
    assert (copy.data / install_id).read_text().strip() == found
