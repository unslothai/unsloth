# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Portable builds: one folder with app/<build>/ (never written to) and data/ (everything else).

Standard library only: activate() runs before any other import. Not the same as
storage_roots.portable_mode(), which is also true for a normal install under UNSLOTH_HOME.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
import sys
import threading
import time
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, MutableMapping, Optional

MARKER = "portable.json"
STATE = "portable-state.json"
CURRENT = "current.txt"
PREVIOUS = "previous.txt"
# Points a staged version's self-test at a scratch folder instead of the user's data/.
DATA_ENV = "UNSLOTH_PORTABLE_DATA"
# Set for our own child processes, so a value the launcher set on purpose is not reset.
_ACTIVE_ENV = "UNSLOTH_PORTABLE_ACTIVE"
# A Unix socket path has room for about 100 bytes, and multiprocessing adds about 35 of its own.
_MAX_POSIX_TMP = 64

# A shell or a normal install on the same computer may export these; each would move files outside.
_INHERITED = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONPYCACHEPREFIX",
    "VIRTUAL_ENV",
    "STUDIO_HOME",
    "UNSLOTH_CACHE_DIR",
    "UNSLOTH_COMPILE_LOCATION",
    "UNSLOTH_STUDIO_MANAGED_LLAMA_CPP_PATH",
    "UNSLOTH_STUDIO_SANDBOX_HOME",
    "LLAMA_SERVER_PATH",
    "WHISPER_SERVER_PATH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_XET_CACHE",
    "HF_ASSETS_CACHE",
    "HF_DATASETS_CACHE",
    "HF_MODULES_CACHE",
    "HF_STORED_TOKENS_PATH",
    "TRANSFORMERS_CACHE",
    "TORCH_HOME",
    "TRITON_HOME",
    "DATA_DESIGNER_HOME",
    "NPM_CONFIG_CACHE",
)


@dataclass(frozen = True)
class PortableBuild:
    root: Path
    app: Path
    version: str
    target: str
    asset: str
    repo: str

    @property
    def versions(self) -> Path:
        return self.root / "app"

    @property
    def data(self) -> Path:
        override = (os.environ.get(DATA_ENV) or "").strip()
        return Path(override) if override else self.root / "data"

    def bundled(self, name: str) -> Path:
        return self.app / name


def read_build(app: Path) -> Optional[PortableBuild]:
    try:
        marker = json.loads((app / MARKER).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict) or app.parent.name != "app":
        return None
    values = [marker.get(key) for key in ("version", "target", "asset", "repo")]
    if not all(isinstance(value, str) and value for value in values):
        return None
    return PortableBuild(app.parent.parent, app, *values)


@lru_cache(maxsize = 1)
def portable_build() -> Optional[PortableBuild]:
    """The build this interpreter belongs to; the bundled Python is app/<build>/python."""
    return read_build(Path(sys.base_prefix).parent)


def is_portable() -> bool:
    return portable_build() is not None


def not_in_portable(what: str) -> Optional[str]:
    """Instead of advice to reinstall, for a feature that needs PyTorch. None in other installs."""
    if not is_portable():
        return None
    return (
        f"Portable builds are for chat. {what} needs the normal Unsloth install, "
        "which can be on the same computer."
    )


def may_clear(path: Path) -> bool:
    """Cleaning caches in a portable build leaves those of the computer alone."""
    build = portable_build()
    return build is None or path.resolve().is_relative_to(build.data.resolve())


def engine_dir(managed_root: Path) -> Path:
    """Where the managed llama.cpp is: below managed_root, or in a portable build."""
    build = portable_build()
    return build.bundled("llama.cpp") if build else managed_root / "llama.cpp"


def environment(build: PortableBuild) -> dict[str, str]:
    data = build.data
    cache = data / "cache"
    values = {
        "UNSLOTH_PORTABLE": "1",
        "UNSLOTH_NO_TORCH": "1",
        "UNSLOTH_HOME": data,
        "UNSLOTH_STUDIO_HOME": data / "studio",
        "UNSLOTH_LLAMA_CPP_PATH": build.bundled("llama.cpp"),
        # The build script puts whisper-server beside llama-server: they use the same libraries.
        "UNSLOTH_WHISPER_CPP_PATH": build.bundled("llama.cpp"),
        "UNSLOTH_STUDIO_DOCUMENTS_HOME": data / "documents",
        "UNSLOTH_STUDIO_PROJECTS_HOME": data / "projects",
        "UNSLOTH_STUDIO_SKILLS_HOME": data / "skills",
        "HF_TOKEN_PATH": data / "huggingface" / "token",
        "XDG_CACHE_HOME": cache,
        # Tools of the computer that Unsloth starts, for example npx for an MCP server.
        "UV_CACHE_DIR": cache / "uv",
        "PIP_CACHE_DIR": cache / "pip",
        "npm_config_cache": cache / "npm",
        "BUN_INSTALL_CACHE_DIR": cache / "bun",
        "NUMBA_CACHE_DIR": cache / "numba",
        "TRITON_CACHE_DIR": cache / "triton",
        "UNSLOTH_FP8_CACHE_DIR": cache,
        "MPLCONFIGDIR": cache / "matplotlib",
        "CUDA_CACHE_PATH": cache / "cuda",
        "__GL_SHADER_DISK_CACHE_PATH": cache,
        "PYTHONNOUSERSITE": "1",
        # The bundled bytecode is complete, so nothing has to be written next to it.
        "PYTHONDONTWRITEBYTECODE": "1",
        # The bundled packages change only with the whole build.
        "UNSLOTH_DISABLE_MLX_AUTOREPAIR": "1",
        "UNSLOTH_DISABLE_DIFFUSERS_AUTOREPAIR": "1",
        "RAG_VEC_ANN_AUTO_INSTALL": "0",
    }
    tmp = data / "tmp"
    if os.name == "nt" or len(os.fsencode(tmp)) <= _MAX_POSIX_TMP:
        values.update(TMPDIR = tmp, TEMP = tmp, TMP = tmp)
    return {name: str(value) for name, value in values.items()}


def activate(env: Optional[MutableMapping[str, str]] = None) -> Optional[PortableBuild]:
    """Overwrites rather than defaults: the folder decides, not what the computer exports."""
    env = os.environ if env is None else env
    build = portable_build()
    if build is None or env.get(_ACTIVE_ENV) == str(build.app):
        return build
    for name in _INHERITED:
        env.pop(name, None)
    values = environment(build)
    for name in (
        "TMPDIR",
        "UNSLOTH_HOME",
        "UNSLOTH_STUDIO_HOME",
        "MPLCONFIGDIR",
        "CUDA_CACHE_PATH",
    ):
        if name in values:
            _make_dir(Path(values[name]))
    _make_dir(Path(values["HF_TOKEN_PATH"]).parent)
    env.update(values)
    env[_ACTIVE_ENV] = str(build.app)
    _forget_servers_of_original(build)
    if env is os.environ:
        sys.dont_write_bytecode = True
    return build


def _make_dir(path: Path) -> None:
    try:
        path.mkdir(mode = 0o700, parents = True, exist_ok = True)
    except OSError as exc:
        raise SystemExit(
            f"Unsloth cannot write to {path} ({exc.strerror or exc}). "
            "Move the portable folder somewhere you can write to and start it again."
        ) from None


def _forget_servers_of_original(build: PortableBuild) -> None:
    """In a copy, "studio stop" and the search for a free port would take its servers for their own."""
    was = _read_state(build.data).get("root")
    try:
        if not isinstance(was, str) or not was or os.path.samefile(was, build.root):
            return
    except OSError:
        # Moved, not copied: these are this folder's own servers.
        return
    for name in ("studio*.pid", "studio-starting-*.marker"):
        for record in (build.data / "studio").glob(name):
            with suppress(OSError):
                record.unlink()


def _write_atomic(path: Path, text: str) -> None:
    fresh = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(fresh, "w", encoding = "utf-8", newline = "\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        replace(fresh, path)
    finally:
        fresh.unlink(missing_ok = True)


def replace(source: Path, target: Path) -> None:
    """Windows antivirus or a launcher reading the file can hold it for a moment."""
    for attempt in range(20):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 19:
                raise
            time.sleep(0.25)


def _read_name(path: Path) -> str:
    try:
        name = path.read_text(encoding = "utf-8").strip()
    except (OSError, ValueError):
        return ""
    return name if name and Path(name).name == name else ""


def _read_state(data: Path) -> dict:
    try:
        state = json.loads((data / STATE).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def databases(data: Path) -> list[Path]:
    studio = data / "studio"
    names = ("*.db", "auth/*.db", "rag/*.db", "file_history/index.sqlite")
    return [
        path
        for home in (studio, *studio.glob("accounts/*"))
        for name in names
        for path in home.glob(name)
        if path.is_file()
    ]


# The columns and JSON fields that can hold a path, by name. Titles, prompts and the names of presets
# have other names.
_PATH_NAME = re.compile(r"(path|dir|folder|model|repo|id)$", re.IGNORECASE)
# Settings, those of one chat, and the folders of a project. Messages stay as they were written.
_JSON_COLUMNS = {"value_json", "settings_json", "working_folders"}
# Paths that the desktop app saves: browser_downloads.rs and native_file_dialogs.rs.
_DESKTOP_FILES = ("browser-download-folder.json", "browser-downloads.json", "last-save-dir.txt")
_QUANT = re.compile(r"::?[\w.-]+$")


def _moved(value: str, old: str, new: str) -> str:
    """The new place of old or a path below it. Another folder with a longer name is not one."""
    windows = "\\" in old
    # A folder that is a whole drive ends with a separator.
    old, new = old.rstrip("\\/"), new.rstrip("\\/")
    start, rest = value[: len(old)], value[len(old) :]
    if windows:
        # Windows ignores case, and a saved path can have forward slashes.
        start, old = start.replace("/", "\\").lower(), old.lower()
        if "\\" not in value:
            new = new.replace("\\", "/")
    if not old or start != old or (rest and rest[0] not in ("\\/" if windows else "/")):
        return value
    return new + rest


def _moved_json(value: Any, move: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return move(value)
    if isinstance(value, list):
        return [_moved_json(item, move) for item in value]
    if not isinstance(value, dict):
        return value
    changed = {
        move(key): item
        if isinstance(item, str) and not _PATH_NAME.search(key)
        else _moved_json(item, move)
        for key, item in value.items()
    }
    # The drive the folder was on: library.locations, backup.
    for folder, mount in (("path", "mount"), ("folder", "folder_mount")):
        if mount in changed and changed.get(folder) != value.get(folder):
            changed[mount] = None
    return changed


def _renew_identities(conn: sqlite3.Connection, root: str) -> None:
    """The app refuses a chosen folder whose device or inode changed, as both do in a copy. It adds
    the stable identity by itself when only these two are saved."""

    def found(path: Optional[str]) -> Optional[tuple[int, int]]:
        if not path or not Path(path).is_relative_to(root) or not os.path.isdir(path):
            return None
        info = os.lstat(path)
        return info.st_dev, info.st_ino

    def rows(table: str, *columns: str) -> list[tuple]:
        known = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
        if not known.issuperset(columns):
            return []
        return conn.execute(f"SELECT rowid, {', '.join(columns)} FROM {table}").fetchall()

    names = ("working_folder", "working_folder_identity", "working_folders")
    for row, path, identity, history in rows("chat_projects", *names):
        if identity and (now := found(path)):
            conn.execute(
                "UPDATE chat_projects SET working_folder_identity = ?, "
                "working_folder_stable_identity = NULL WHERE rowid = ?",
                ("{}:{}".format(*now), row),
            )
        folders = json.loads(history or "[]")
        # The last one with a path is the folder that is there. The others were replaced before.
        for path, folder in {folder.get("workingFolder"): folder for folder in folders}.items():
            if folder.get("workingFolderIdentity") and (now := found(path)):
                folder["workingFolderIdentity"] = "{}:{}".format(*now)
                folder["workingFolderStableIdentity"] = None
        if folders:
            conn.execute(
                "UPDATE chat_projects SET working_folders = ? WHERE rowid = ?",
                (json.dumps(folders), row),
            )
    for row, path, _ in rows("linked_folders", "path", "root_device"):
        if now := found(path):
            # As folder_sync._store_identity(): SQLite has no larger integers.
            saved = [value if value < 2**63 else f"x{value:x}" for value in now]
            conn.execute(
                "UPDATE linked_folders SET root_device = ?, root_inode = ?, "
                "root_stable_identity = NULL WHERE rowid = ?",
                (*saved, row),
            )


def _follow_move(data: Path, old: str, new: str) -> None:
    """The databases and the desktop app's files hold absolute paths. A value changes only if it
    names something that is in the new place, so text that mentions the old folder stays as it was
    written."""

    def move(value: str) -> str:
        moved = _moved(value, old, new)
        if moved == value:
            return value
        # The id of a model can end with ":quant" or "::quant".
        there = os.path.lexists(moved) or os.path.lexists(_QUANT.sub("", moved))
        return moved if there else value

    def move_json(text: str) -> str:
        try:
            value = json.loads(text)
        except ValueError:
            return text
        fresh = _moved_json(value, move)
        return text if fresh == value else json.dumps(fresh)

    for database in databases(data):
        try:
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.create_function("moved", 1, move)
                conn.create_function("moved_json", 1, move_json)
                for _, table, kind, *_ in conn.execute("PRAGMA main.table_list").fetchall():
                    if kind != "table" or table.startswith("sqlite_"):
                        continue
                    for _, column, *_ in conn.execute(f'PRAGMA table_info("{table}")').fetchall():
                        if column in _JSON_COLUMNS:
                            fresh = f'moved_json("{column}")'
                        elif _PATH_NAME.search(column):
                            fresh = f'moved("{column}")'
                        else:
                            continue
                        conn.execute(
                            f'UPDATE OR IGNORE "{table}" SET "{column}" = {fresh} '
                            f'WHERE typeof("{column}") = \'text\' AND "{column}" <> {fresh}'
                        )
                _renew_identities(conn, new)
        except sqlite3.OperationalError as exc:
            # In use or a full disk. The next start tries again: the new place is not recorded yet.
            raise SystemExit(
                f"Unsloth did not start, because its folder was moved and it could not update the "
                f"paths in {database} ({exc}). Close other programs that use it and start again."
            ) from None
        except sqlite3.DatabaseError as exc:
            # Damaged before the move, which the rest of Unsloth tolerates.
            print(f"Could not update the paths in {database}: {exc}", file = sys.stderr)
    for name in _DESKTOP_FILES:
        path = data / "desktop" / name
        try:
            text = path.read_text(encoding = "utf-8")
        except (OSError, ValueError):
            continue
        fresh = move_json(text) if path.suffix == ".json" else move(text.strip())
        if fresh != text:
            _write_atomic(path, fresh)


def _renew_install_id(data: Path, old: str, new: str) -> None:
    """The desktop app takes a server with its own install id for its own, also that of a copy."""
    try:
        same = os.path.samefile(old, new)
    except OSError:
        same = False
    # The desktop app has already done it for the server that it starts.
    if not same and os.environ.get("UNSLOTH_STUDIO_DESKTOP_OWNER_KIND") != "tauri":
        path = data / "studio" / "share" / "studio_install_id"
        if path.is_file():
            _write_atomic(path, secrets.token_hex(32) + "\n")


def _seed(build: PortableBuild) -> None:
    """The document search model goes where a download would have put it."""
    from_dir = build.bundled("seed") / "hub"
    if not from_dir.is_dir():
        return
    to_dir = build.data / "studio" / "cache" / "huggingface" / "hub"
    for repo in from_dir.iterdir():
        target = to_dir / repo.name
        if target.exists():
            continue
        partial = to_dir / f".{repo.name}.partial"
        shutil.rmtree(partial, ignore_errors = True)
        shutil.copytree(repo, partial)
        partial.rename(target)


def prepare_data() -> None:
    """Before the server opens a database. Follows a moved folder and a version change."""
    build = portable_build()
    if build is None:
        return
    data = build.data
    state = _read_state(data)
    root = str(build.root)
    ran = state.get("build")
    if isinstance(ran, str) and ran != build.app.name:
        # Also after unpacking a newer archive over the folder, which skips switch_to().
        if not os.environ.get(DATA_ENV) and read_build(build.versions / ran):
            _write_atomic(build.versions / PREVIOUS, ran + "\n")
    was = state.get("root")
    # Another computer can have a copy at the same path.
    info = os.stat(root)
    place = f"{info.st_dev}:{info.st_ino}"
    if isinstance(was, str) and was and (was, state.get("place")) != (root, place):
        _follow_move(data, was, root)
        if was != root:
            _renew_install_id(data, was, root)
    _seed(build)
    fresh = {"build": build.app.name, "root": root, "place": place}
    if state != fresh:
        _write_atomic(data / STATE, json.dumps(fresh) + "\n")
    if ran and ran != build.app.name and not os.environ.get(DATA_ENV):
        threading.Thread(target = _remove_old_builds, args = (build,), daemon = True).start()


def current_name(build: PortableBuild) -> str:
    return _read_name(build.versions / CURRENT)


def previous_name(build: PortableBuild) -> str:
    name = _read_name(build.versions / PREVIOUS)
    return name if name and read_build(build.versions / name) else ""


def switch_to(build: PortableBuild, name: str) -> None:
    """One file decides which build starts, so an interruption leaves the old or the new one."""
    if read_build(build.versions / name) is None:
        raise ValueError(f"{name} is not a complete build in {build.versions}")
    current = current_name(build)
    if current == name:
        return
    if current:
        _write_atomic(build.versions / PREVIOUS, current + "\n")
    _write_atomic(build.versions / CURRENT, name + "\n")


@contextmanager
def update_lock(build: PortableBuild) -> Iterator[bool]:
    """Yields False when another process is updating this folder. The OS drops the lock on exit."""
    build.data.mkdir(parents = True, exist_ok = True)
    with open(build.data / "update.lock", "a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


def _remove_old_builds(build: PortableBuild) -> None:
    """Keeps the running, the selected and the previous build, and folders that are not builds."""
    with update_lock(build) as locked:
        if not locked:
            return
        keep = {build.app.name, current_name(build), previous_name(build)}
        for entry in build.versions.iterdir():
            if entry.name not in keep and read_build(entry):
                shutil.rmtree(entry, ignore_errors = True)
