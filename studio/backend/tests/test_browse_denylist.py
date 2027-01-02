# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Browse endpoints re-apply the add_scan_folder denylist, so allowlisted roots still hide /etc."""

from __future__ import annotations

import ast
import ntpath
import os
import posixpath
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from hub.storage import scan_folders
from storage import studio_db
from utils.paths.external_media import is_local_filesystem_root


_BACKEND_ROOT = Path(__file__).resolve().parent.parent


class _HTTPException(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


_WIN_ENV_OS = SimpleNamespace(
    sep = "\\",
    environ = {
        "SystemRoot": r"C:\Windows",
        "ProgramFiles": r"C:\Program Files",
        "ProgramFiles(x86)": r"C:\Program Files (x86)",
    },
    path = SimpleNamespace(normcase = ntpath.normcase),
)


def _act_as_windows(monkeypatch):
    monkeypatch.setattr(studio_db, "os", _WIN_ENV_OS)
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Windows")


@pytest.mark.parametrize(
    "path",
    [
        "/etc",
        "/etc/ssl/private",
        "/proc",
        "/proc/1",
        "/sys",
        "/dev",
        "/boot",
        "/run",
        "/run/systemd/private",
        "/run/media",
        "/run/media/dspofu",
    ],
)
def test_is_denied_system_path_linux_denies_system_dirs(monkeypatch, path):
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    assert studio_db.is_denied_system_path(path) is True


@pytest.mark.parametrize(
    "path",
    ["/run/media/dspofu/nvmeB", "/run/media/dspofu/nvmeB/models"],
)
def test_is_denied_system_path_linux_allows_run_media_mounts(monkeypatch, path):
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    assert studio_db.is_denied_system_path(path) is False


@pytest.mark.parametrize(
    "path",
    ["/etc-backup", "/etcetera", "/home/u/models", "/mnt/data", "/devices", "/", "/opt/models"],
)
def test_is_denied_system_path_linux_allows_non_system(monkeypatch, path):
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    assert studio_db.is_denied_system_path(path) is False


def test_hub_storage_reexports_the_one_store():
    names = [name for name in vars(scan_folders) if hasattr(studio_db, name) and name[0] != "_"]
    assert {"add_scan_folder_with_status", "is_denied_system_path"} <= set(names)
    for name in names:
        assert getattr(scan_folders, name) is getattr(studio_db, name), name


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Windows",
        r"C:\Windows\System32",
        r"c:\windows",
        r"C:\WINDOWS\Temp",
        r"C:\Program Files",
        r"C:\Program Files\x",
        r"C:\Program Files (x86)\y",
        r"c:\program files",
    ],
)
def test_is_denied_system_path_windows_denies_system_dirs(monkeypatch, path):
    _act_as_windows(monkeypatch)
    assert studio_db.is_denied_system_path(path) is True


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Models",
        r"D:\models",
        r"C:\WindowsApps",
        r"C:\ProgramData",
        r"C:\Program Files Extra",
        r"E:\gguf",
        r"C:\Users\me\models",
    ],
)
def test_is_denied_system_path_windows_allows_non_system(monkeypatch, path):
    _act_as_windows(monkeypatch)
    assert studio_db.is_denied_system_path(path) is False


@pytest.mark.parametrize(
    "path, denied",
    [
        (r"\\wsl$\Ubuntu\etc", True),
        (r"\\wsl$\Ubuntu\etc.", True),
        (r"\\wsl$\Ubuntu\.\etc", True),
        (r"\\.\UNC\wsl$\Ubuntu\etc", True),
        (r"\\wsl.localhost\Ubuntu\proc\1", True),
        (r"\\wsl$\Ubuntu\sys", True),
        (r"\\wsl$\Ubuntu\dev", True),
        (r"\\wsl$\Ubuntu\boot", True),
        (r"\\wsl$\Ubuntu\root", True),
        (r"\\wsl$\Ubuntu\run", True),
        (r"\\wsl$\Ubuntu\usr", True),
        (r"\\?\UNC\wsl.localhost\Ubuntu\var\lib\apt", True),
        (r"\\wsl$\Ubuntu\var\lib.", True),
        (r"\\wsl$\Ubuntu\var\run", True),
        (r"\\wsl$\Ubuntu\mnt", True),
        (r"\\wsl$\Ubuntu\mnt\wsl", True),
        (r"\\wsl$\Ubuntu\mnt\wslg", True),
        (r"\\wsl$\Ubuntu\mnt\c", True),
        (r"\\wsl$\Ubuntu\mnt\c.", True),
        (r"\\wsl$\Ubuntu\mnt\c\Windows", True),
        (r"\\wsl$\Ubuntu\home\u\projects\demo", False),
        (r"\\wsl$\Ubuntu\var\tmp\work", False),
        (r"\\wsl$\Ubuntu\mnt\data\proj", False),
        (r"\\wsl$\Ubuntu\etc-backup", False),
    ],
)
def test_is_denied_system_path_windows_checks_wsl_linux_dirs(monkeypatch, path, denied):
    _act_as_windows(monkeypatch)
    assert studio_db.is_denied_system_path(path) is denied


_POSIX_SEP = pytest.mark.skipif(sys.platform == "win32", reason = "simulates a POSIX host")


@pytest.mark.parametrize(
    "system, path, denied",
    [
        ("Windows", r"\\?\C:\Windows\Temp\x", True),
        ("Windows", r"\\?\c:\program files\y", True),
        ("Windows", r"\\?\C:\WINDOWS", True),
        ("Windows", r"\\.\C:\Windows\Temp", True),
        ("Windows", r"\\?\D:\models", False),
        ("Windows", r"\\?\UNC\server\share\Windows", False),
        pytest.param("Darwin", "/LIBRARY/x", True, marks = _POSIX_SEP),
        pytest.param("Darwin", "/library", True, marks = _POSIX_SEP),
        pytest.param("Darwin", "/private/TMP/x", True, marks = _POSIX_SEP),
        pytest.param("Darwin", "/SYSTEM/Volumes", True, marks = _POSIX_SEP),
        pytest.param("Darwin", "/Users/me/Library-Backup", False, marks = _POSIX_SEP),
        pytest.param("Darwin", "/Volumes/Drive/library", False, marks = _POSIX_SEP),
    ],
)
def test_is_denied_system_path_sees_through_spelling(system, path, denied, monkeypatch):
    if system == "Windows":
        _act_as_windows(monkeypatch)
    else:
        monkeypatch.setattr(studio_db.platform, "system", lambda: system)
    assert studio_db.is_denied_system_path(path) is denied


@_POSIX_SEP
def test_wsl_windows_folders_stay_denied_under_a_run_media_automount_root(monkeypatch):
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    monkeypatch.setattr(studio_db._path_utils, "_IS_WSL", True)
    monkeypatch.setattr(studio_db._path_utils, "_WSL_AUTOMOUNT_ROOT", "/run/media/me/")
    assert studio_db.is_denied_system_path("/run/media/me/c/Windows/System32")
    assert not studio_db.is_denied_system_path("/run/media/me/c/models")


@_POSIX_SEP
def test_is_within_any_compares_like_the_disk(monkeypatch):
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Darwin")
    assert studio_db.is_within_any("/Users/Me/Library/CACHES/x", ["/Users/me/Library/Caches"])
    assert not studio_db.is_within_any("/Users/me/Library/Caches2", ["/Users/me/Library/Caches"])
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    assert not studio_db.is_within_any("/TMP/x", ["/tmp"])
    assert studio_db.is_within_any("/tmp", ["/tmp/"])


@_POSIX_SEP
def test_a_case_sensitive_macos_volume_keeps_case_apart(monkeypatch):
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(studio_db, "macos_volume_ignores_case", lambda path: False)
    assert studio_db.is_denied_system_path("/Library/x")
    assert not studio_db.is_denied_system_path("/library/models")
    assert not studio_db.is_within_any("/Users/Me/Library/CACHES/x", ["/Users/me/Library/Caches"])


def test_adding_and_project_delete_apply_the_whole_denylist(tmp_path, monkeypatch):
    workspace = tmp_path.resolve() / "Demo-p1"
    workspace.mkdir()
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(studio_db, "macos_volume_ignores_case", lambda _path: True)
    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: [str(workspace).upper()])
    with pytest.raises(ValueError, match = "is not allowed"):
        studio_db.add_scan_folder(str(workspace))
    studio_db.delete_project_workspace({"id": "p1", "rootPath": str(workspace)})
    assert workspace.is_dir()


@_POSIX_SEP
@pytest.mark.parametrize("volume, removed", [("/srv", True), ("/run/media/me/usb", False)])
def test_project_delete_skips_every_denied_prefix(monkeypatch, volume, removed):
    root = f"{volume}/Projects/Demo-p1"
    deleted = []
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    monkeypatch.setattr(studio_db.Path, "exists", lambda _path: True)
    monkeypatch.setattr(studio_db.Path, "is_dir", lambda _path: True)
    monkeypatch.setattr(studio_db.shutil, "rmtree", lambda path: deleted.append(str(path)))
    studio_db.delete_project_workspace({"id": "p1", "rootPath": root})
    assert deleted == ([root] if removed else [])


@pytest.mark.skipif(sys.platform != "darwin", reason = "asks the real macOS volume")
def test_macos_volume_case_is_asked_of_the_nearest_existing_folder():
    from utils.paths.path_utils import macos_volume_ignores_case
    assert macos_volume_ignores_case("/no/such/folder/here") == macos_volume_ignores_case("/")


def _extract_resolver():
    """Extract the legacy browse resolver; its inline imports use the real storage.studio_db policy."""
    src = (_BACKEND_ROOT / "routes" / "models.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    names = {
        "_normalize_browse_request_path",
        "_browse_relative_parts",
        "_match_browse_child",
        "_resolve_browse_target",
    }
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    module = ast.Module(body = funcs, type_ignores = [])
    ast.fix_missing_locations(module)
    ns = {
        "os": os,
        "Path": Path,
        "Optional": Optional,
        "HTTPException": _HTTPException,
        "_is_path_inside_allowlist": _extract_is_inside(_FOLDER_BROWSER),
        "logger": SimpleNamespace(warning = lambda *a, **k: None, debug = lambda *a, **k: None),
    }
    exec(compile(module, "<extracted routes/models.py>", "exec"), ns)
    return ns["_resolve_browse_target"]


def test_resolve_browse_target_blocks_etc_via_root():
    resolve = _extract_resolver()
    with pytest.raises(_HTTPException) as exc:
        resolve("/etc", [Path("/")])
    assert exc.value.status_code == 403


def test_resolve_browse_target_blocks_stale_denied_root(tmp_path, monkeypatch):
    # Use a tmp-based denied prefix: macOS tmp is already under /private/var.
    denied = (tmp_path / "sysfake").resolve()
    denied.mkdir()
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: [str(denied)])
    resolve = _extract_resolver()
    with pytest.raises(_HTTPException) as exc:
        resolve(str(denied), [denied])
    assert exc.value.status_code == 403
    assert "System directories" in exc.value.detail


def test_resolve_browse_target_allows_root_itself():
    resolve = _extract_resolver()
    assert resolve("/", [Path("/")]) == Path("/")


def test_resolve_browse_target_allows_legit_nested_dir(tmp_path, monkeypatch):
    # Force the Linux denylist: macOS tmp lives under denied /private/var.
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    resolve = _extract_resolver()
    base = tmp_path / "allowed"
    sub = base / "models" / "gguf"
    sub.mkdir(parents = True)
    assert resolve(str(sub), [base]) == sub.resolve()


def test_resolve_browse_target_symlink_escape_blocked(tmp_path):
    resolve = _extract_resolver()
    base = tmp_path / "allowed"
    base.mkdir()
    link = base / "escape"
    try:
        link.symlink_to("/etc", target_is_directory = True)
    except OSError:
        pytest.skip("symlinks unsupported on this host")
    with pytest.raises(_HTTPException) as exc:
        resolve(str(link), [base])
    assert exc.value.status_code == 403


_FOLDER_BROWSER = ["hub", "services", "models", "folder_browser.py"]


def _extract_is_inside(rel_parts, *, os_module = os):
    src = _BACKEND_ROOT.joinpath(*rel_parts).read_text(encoding = "utf-8")
    tree = ast.parse(src)
    funcs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_is_path_inside_allowlist"
    ]
    module = ast.Module(body = funcs, type_ignores = [])
    ast.fix_missing_locations(module)
    ns = {"os": os_module, "Path": Path}
    exec(compile(module, f"<extracted {'/'.join(rel_parts)}>", "exec"), ns)
    return ns["_is_path_inside_allowlist"]


# ntpath with no-FS realpath so UNC containment runs on POSIX CI.
_WIN_OS = SimpleNamespace(
    sep = ntpath.sep,
    path = SimpleNamespace(
        realpath = lambda p: ntpath.normpath(str(p)),
        normcase = ntpath.normcase,
        splitdrive = ntpath.splitdrive,
        dirname = ntpath.dirname,
        commonpath = ntpath.commonpath,
    ),
)

# Not os.path: on a Windows host "/" resolves to a drive.
_POSIX_OS = SimpleNamespace(
    sep = "/",
    path = SimpleNamespace(
        realpath = posixpath.normpath,
        normcase = posixpath.normcase,
        splitdrive = posixpath.splitdrive,
        dirname = posixpath.dirname,
        commonpath = posixpath.commonpath,
    ),
)


def test_the_model_browser_uses_the_hub_check():
    from hub.services.models import folder_browser
    from routes import models
    assert models._is_path_inside_allowlist is folder_browser._is_path_inside_allowlist


def test_allowlist_posix_root_covers_only_itself():
    # A bare "/" allowlist entry authorizes only "/", not its descendants.
    hub = _extract_is_inside(_FOLDER_BROWSER, os_module = _POSIX_OS)
    for tgt in ["/var", "/root", "/home", "/usr", "/opt", "/etc"]:
        assert hub(tgt, ["/"]) is False
    assert hub("/", ["/"]) is True


def test_hub_allowlist_authorizes_normal_nested_dir(tmp_path):
    hub = _extract_is_inside(_FOLDER_BROWSER)
    base = tmp_path / "allowed"
    sub = base / "models" / "gguf"
    sub.mkdir(parents = True)
    assert hub(sub, [base]) is True
    assert hub(base, [base]) is True


def test_add_scan_folder_rejects_filesystem_root(monkeypatch):
    monkeypatch.setattr(studio_db.platform, "system", lambda: "Linux")
    with pytest.raises(ValueError, match = "filesystem root"):
        studio_db.add_scan_folder("/")


# Reject local roots like "/" and "C:\\" but not a UNC share root.
@pytest.mark.parametrize(
    "path, pathmod, expected",
    [
        ("/", posixpath, True),
        ("C:\\", ntpath, True),
        ("c:\\", ntpath, True),
        ("D:\\", ntpath, True),
        (r"\\server\share", ntpath, False),
        (r"\\nas\models", ntpath, False),
        ("//server/share", ntpath, False),
        (r"\\wsl$\Ubuntu", ntpath, True),
        (r"\\wsl.localhost\Ubuntu", ntpath, True),
        (r"\\?\UNC\wsl.localhost\Ubuntu", ntpath, True),
        ("//?/UNC/wsl.localhost/Ubuntu", ntpath, True),
        ("//wsl$/Ubuntu", ntpath, True),
        (r"\\wsl$\Ubuntu\home\u", ntpath, False),
        (r"\\?\C:" + "\\", ntpath, True),
        (r"\\.\C:" + "\\", ntpath, True),
        (r"\\?\C:", ntpath, True),
        (r"\\.\C:", ntpath, True),
        (r"\\?\Volume{2f8e6d31-0000-0000-0000-100000000000}" + "\\", ntpath, True),
        (r"\\.\Volume{2f8e6d31-0000-0000-0000-100000000000}", ntpath, True),
        (r"\\?\UNC\server\share", ntpath, False),
        ("C:\\Models", ntpath, False),
        (r"\\server\share\models", ntpath, False),
        (r"\\?\C:\Users\me\models", ntpath, False),
        (r"\\?\Volume{2f8e6d31-0000-0000-0000-100000000000}\models", ntpath, False),
        ("/home/user", posixpath, False),
    ],
)
def test_is_local_filesystem_root(path, pathmod, expected):
    assert is_local_filesystem_root(path, _pathmod = pathmod) is expected


def test_add_scan_folder_uses_the_shared_local_root_helper():
    src = (_BACKEND_ROOT / "storage" / "studio_db.py").read_text(encoding = "utf-8")
    assert "is_local_filesystem_root(normalized)" in src


# commonpath raises on a bare UNC share, so containment uses a prefix test.
def test_unc_share_root_authorizes_its_descendants():
    is_inside = _extract_is_inside(_FOLDER_BROWSER, os_module = _WIN_OS)
    root = [Path(r"\\server\share")]
    assert is_inside(Path(r"\\server\share"), root) is True
    assert is_inside(Path(r"\\server\share\models"), root) is True
    assert is_inside(Path(r"\\server\share\a\b\c"), root) is True
    assert is_inside(Path(r"\\SERVER\SHARE\Models"), root) is True
    assert is_inside(Path(r"\\server\share2\models"), root) is False
    assert is_inside(Path(r"C:\models"), root) is False
