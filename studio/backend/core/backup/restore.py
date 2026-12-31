# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""stage() unpacks a checked backup beside the data; apply_pending_restore() swaps it in at the next
start. The marker names every move before the first, so a start after a crash can finish or undo it."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import time
import uuid
from contextlib import closing, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import unquote

from core.backup import BackupBusy, BackupError, archive, contents, limits
from loggers import get_logger
from storage import sqlite_gate
from storage.db_repair import is_corruption_error
from utils import backup_settings
from utils.account_context import run_as
from utils.paths.path_utils import same_path
from utils.paths.storage_roots import shared_project_workspaces_root, studio_root
from utils.project_workspace_settings import PROJECT_FOLDER_NAMES_SETTING_KEY

logger = get_logger(__name__)

FOLDER = ".restore"
KEPT_PREFIX = "pre-restore-"
_MARKER = "pending.json"
_RESULT = "last.json"
_LOCK = "lock"
_STAGED, _SWAPPING, _UNDOING = "staged", "swapping", "undoing"
_MAX_ATTEMPTS = 3
_LOCK_TIMEOUT_SECONDS = 120
_FAILED = "The backup could not be restored, so your data was left as it was."

_LOCATIONS_SETTING = "library.locations"
KEPT_SETTINGS = (
    "backup",
    "projects_home",
    "projects_home_history",
    "hugging_face_cache_home",
    "hugging_face_cache_history",
    "hugging_face_download_homes",
    "custom_llama_cpp_path",
    "trusted_tool_folders",
    "network_settings",
    "keyless_api_access_scope",
    "keyless_api_access_tools",
    "lan_access_auto_start",
    "lan_access_port",
    "lan_access_addresses",
    "remote_access_auto_start",
    "remote_access_allow_tools",
    "remote_access_allow_mcp",
    "cors_allowed_origins",
    "cors_allow_loopback",
    "preview_public_sharing_enabled",
    "studio_mcp_enabled",
    "studio_mcp_disabled_tools",
    "managed_private_provider_urls_allowed",
    "mxc_allow_dacl_fallback",
    "mxc_persistent_read_grants",
    "computer_use_enabled",
    "computer_use_allowed_apps",
    "computer_use_blocked_apps",
)

startup_error: Optional[str] = None


def _write_json(path: Path, value: dict) -> None:
    scratch = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(scratch, "w", encoding = "utf-8") as handle:
            json.dump(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(scratch, path)
        _sync_folder(path.parent)
    finally:
        scratch.unlink(missing_ok = True)


def _read_json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(path.read_text(encoding = "utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def _sync_folder(folder: Path) -> None:
    if os.name == "nt":
        return
    try:
        handle = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


def _marker(root: Path) -> Optional[dict]:
    try:
        return _read_json(root / FOLDER / _MARKER)
    except (OSError, ValueError) as exc:
        logger.error("restore.marker_unreadable", error = str(exc))
        return None


def pending_restore() -> Optional[str]:
    marker = _marker(studio_root())
    return marker["name"] if marker and marker.get("state") == _STAGED else None


def last_restore() -> Optional[dict]:
    try:
        return _read_json(studio_root() / FOLDER / _RESULT)
    except (OSError, ValueError):
        return None


def _refuse_unfinished(root: Path) -> None:
    marker = root / FOLDER / _MARKER
    if marker.exists() and (_marker(root) or {}).get("state") != _STAGED:
        raise BackupBusy("An earlier restore is not finished. Restart Unsloth, then try again.")


def _remove_staging(root: Path, keep: Optional[str] = None) -> None:
    try:
        entries = list((root / FOLDER).iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink() and entry.name != keep:
            shutil.rmtree(entry, ignore_errors = True)


def cancel_pending_restore() -> bool:
    root = studio_root()
    _refuse_unfinished(root)
    if pending_restore() is None:
        return False
    (root / FOLDER / _MARKER).unlink(missing_ok = True)
    _remove_staging(root)
    return True


def _point_documents_here(database: Path, uploads: Path) -> None:
    present = database.parent / "uploads"
    with closing(sqlite3.connect(database)) as conn:
        try:
            rows = conn.execute(
                "SELECT id, stored_path FROM documents WHERE stored_path IS NOT NULL"
            ).fetchall()
        except sqlite3.OperationalError:
            return
        except sqlite3.DatabaseError as exc:
            raise BackupError(archive.DAMAGED) from exc
        moved = []
        for document_id, stored in rows:
            name = str(stored).replace("\\", "/").rsplit("/", 1)[-1]
            if name and str(uploads / name) != stored and (present / name).is_file():
                moved.append((str(uploads / name), document_id))
        conn.executemany("UPDATE documents SET stored_path = ? WHERE id = ?", moved)
        conn.commit()


def _made_here(manifest: archive.Manifest) -> bool:
    try:
        return manifest.install_id == backup_settings.load()["install_id"]
    except sqlite3.Error:
        return True


def _project_folders(database: Path) -> dict[str, str]:
    if not database.is_file():
        return {}
    with closing(sqlite_gate.connect(f"{database.resolve().as_uri()}?mode=ro", uri = True)) as conn:
        if "root_path" not in {row[1] for row in conn.execute("PRAGMA table_info(chat_projects)")}:
            return {}
        return dict(conn.execute("SELECT id, root_path FROM chat_projects WHERE root_path != ''"))


def _surely_gone(folder: str, account_id: Optional[str]) -> bool:
    account = ("Accounts", account_id) if account_id else ()
    default_home = shared_project_workspaces_root().joinpath(*account, "Projects")
    parent = os.path.dirname(folder)
    try:
        # An empty parent folder can be an unplugged drive's mount point; Studio's own never is.
        return bool(os.listdir(parent)) or parent == os.path.realpath(default_home)
    except OSError:
        return False


def _point_projects_here(
    database: Path, current: Path, account_id: Optional[str], made_here: bool
) -> None:
    try:
        here = _project_folders(current)
    except sqlite3.Error as exc:
        logger.warning("restore.current_projects_unreadable", error = str(exc))
        return
    moved, names = [], {}
    for project_id, folder in _project_folders(database).items():
        if os.path.isdir(folder):
            continue
        known = here.get(project_id)
        if known and known != folder:
            moved.append((known, project_id))
        elif not made_here or (not known and _surely_gone(folder, account_id)):
            moved.append((None, project_id))
            names[project_id] = folder.replace("\\", "/").rsplit("/", 1)[-1]
    if not moved:
        return
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executemany("UPDATE chat_projects SET root_path = ? WHERE id = ?", moved)
        if names:
            conn.execute(
                "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT(key) DO UPDATE SET"
                " value_json = json_patch(value_json, excluded.value_json)",
                (
                    PROJECT_FOLDER_NAMES_SETTING_KEY,
                    json.dumps(names),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


def stage(
    path: Path,
    *,
    progress: archive.Progress = lambda _fraction: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> None:
    root = studio_root()
    _refuse_unfinished(root)
    folder = root / FOLDER
    folder.mkdir(mode = 0o700, exist_ok = True)
    current = _marker(root)
    _remove_staging(root, keep = current and current.get("token"))
    token = uuid.uuid4().hex
    staged = folder / token
    try:
        staged.mkdir(mode = 0o700)
        manifest = archive.extract(
            path,
            staged,
            known_accounts = contents.managed_account_ids(),
            progress = progress,
            cancelled = cancelled,
        )
        made_here = _made_here(manifest)
        restored = [a for a in manifest.accounts if (staged / contents.ACCOUNTS / a).is_dir()]
        for account_id in (None, *restored):
            prefix = contents.account_prefix(account_id)
            database = staged / prefix / "studio.db"
            rag = staged / prefix / "rag" / "rag.db"
            if database.is_file():
                archive.check_database(database)
                _point_projects_here(database, root / prefix / "studio.db", account_id, made_here)
            if rag.is_file():
                _point_documents_here(rag, root / prefix / "rag" / "uploads")
        if os.name != "nt":
            for directory, _, _ in os.walk(staged, topdown = False):
                if contents.is_skill(Path(directory).relative_to(staged).as_posix()):
                    with suppress(OSError):
                        os.chmod(directory, 0o700)
                _sync_folder(Path(directory))
        _write_json(
            folder / _MARKER,
            {
                "version": 1,
                "state": _STAGED,
                "name": path.name,
                "token": token,
                "includes_media": manifest.includes_media,
                "accounts": restored,
                "chat_files_skipped": manifest.chat_files_skipped,
            },
        )
    except BaseException:
        shutil.rmtree(staged, ignore_errors = True)
        raise
    _remove_staging(root, keep = token)


def _copy_local_data(conn: sqlite3.Connection, database: Path) -> dict[str, tuple]:
    archive.drop_local_tables(conn)
    if not database.is_file():
        return {}
    try:
        conn.execute("ATTACH DATABASE ? AS live", (database.resolve().as_uri() + "?mode=ro",))
        tables = dict(conn.execute("SELECT name, sql FROM live.sqlite_master WHERE type='table'"))
    except sqlite3.DatabaseError as exc:
        if not is_corruption_error(exc):
            raise
        logger.warning("restore.current_settings_unreadable", error = str(exc))
        return {}
    # Keep the provider endpoints and their credentials together, from this account only.
    for table in archive.LOCAL_TABLES:
        if table in tables:
            conn.execute(tables[table])
            conn.execute(f"INSERT INTO main.{table} SELECT * FROM live.{table}")
    limits.keep_stricter(conn, database, tables)
    if "app_settings" not in tables:
        return {}
    keys = (*KEPT_SETTINGS, _LOCATIONS_SETTING)
    rows = conn.execute(
        "SELECT key, value_json, updated_at FROM live.app_settings"
        f" WHERE key IN ({', '.join('?' * len(keys))})",
        keys,
    )
    return {row[0]: row for row in rows}


def _keep_current_settings(conn: sqlite3.Connection, current: Path, includes_media: bool) -> dict:
    kept = _copy_local_data(conn, current)
    locations = kept.pop(_LOCATIONS_SETTING, None)
    try:
        chosen = json.loads(locations[1]) if locations else {}
    except ValueError:
        chosen = {}
    if not isinstance(chosen, dict):
        chosen = {}
    if not conn.execute("PRAGMA main.table_info(app_settings)").fetchone():
        return chosen
    # Stamp restoreId even for empty backups so browsers reset instead of migrating local prefs.
    from utils.device_sync_settings import CLIENT_PREFERENCES_KEY

    row = conn.execute(
        "SELECT value_json FROM main.app_settings WHERE key=?", (CLIENT_PREFERENCES_KEY,)
    ).fetchone()
    try:
        prefs = json.loads(row[0]) if row else {}
    except ValueError:
        prefs = {}
    prefs = {**(prefs if isinstance(prefs, dict) else {}), "restoreId": uuid.uuid4().hex}
    conn.execute(
        "INSERT INTO main.app_settings (key, value_json, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)"
        " ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
        (CLIENT_PREFERENCES_KEY, json.dumps(prefs)),
    )
    if chosen:
        restored = {"uploads", *(contents.MEDIA_FOLDERS if includes_media else ())}
        remaining = {kind: place for kind, place in chosen.items() if kind not in restored}
        if remaining:
            kept[_LOCATIONS_SETTING] = (_LOCATIONS_SETTING, json.dumps(remaining), locations[2])
    keys = (*KEPT_SETTINGS, _LOCATIONS_SETTING)
    conn.executemany("DELETE FROM main.app_settings WHERE key = ?", [(key,) for key in keys])
    conn.executemany(
        "INSERT INTO main.app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
        kept.values(),
    )
    return chosen


def _fold_log(database: Path) -> None:
    if not database.is_file():
        return
    try:
        uri = f"{database.resolve().as_uri()}?mode=rw"
        with closing(sqlite3.connect(uri, uri = True, timeout = 10.0)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    except sqlite3.Error as exc:
        logger.warning("restore.log_not_folded", error = str(exc))


def _keep_left_out(
    here: Path,
    restored: Path,
    staged: Path,
    *,
    in_skill: bool = False,
) -> None:
    try:
        entries = list(os.scandir(here))
    except OSError as exc:
        logger.warning("restore.skill_file_not_kept", error = str(exc))
        return
    for entry in entries:
        place = restored / entry.name
        if not contents.left_out(entry):
            wanted = place.is_dir() or (in_skill and not os.path.lexists(place))
            if wanted and entry.is_dir() and not contents.is_junction(entry):
                _keep_left_out(Path(entry.path), place, staged, in_skill = True)
            continue
        # Recovery treats an existing destination as complete.
        if os.path.lexists(place):
            continue
        copy = staged / uuid.uuid4().hex
        try:
            if entry.is_dir(follow_symlinks = False):
                shutil.copytree(entry.path, copy, symlinks = True)
            else:
                shutil.copy2(entry.path, copy, follow_symlinks = False)
            restored.mkdir(mode = 0o700, parents = True, exist_ok = True)
            os.rename(copy, place)
        except OSError as exc:
            logger.warning("restore.skill_file_not_kept", error = str(exc))
            shutil.rmtree(copy, ignore_errors = True)


def _switches(path: Path) -> dict:
    try:
        return _read_json(path) or {}
    except (OSError, ValueError):
        return {}


def _with_sidecars(name: str) -> tuple[str, ...]:
    if contents.split_account(name)[1] in contents.DATABASES:
        return (name, *(name + suffix for suffix in contents.SQLITE_SIDECARS))
    return (name,)


def _move(source: Path, target: Path) -> None:
    if os.path.lexists(target):
        raise FileExistsError(f"{target} is in the way")
    target.parent.mkdir(parents = True, exist_ok = True)
    for attempt in range(5):
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 4:
                raise
            time.sleep(0.5)


def _chat_folder(chat: str) -> Path:
    from core.inference import tools

    root = tools.sandbox_root()
    folder = tools._ensure_session_dir(root, chat)
    if not tools._contained_in_root(folder, root) or not tools._owned_by_session(folder, chat):
        raise OSError("No managed folder for this chat")
    with suppress(OSError):
        os.chmod(folder, 0o700)
    return Path(os.path.realpath(folder))


def _point_history_here(staged: Path, account_id: Optional[str]) -> None:
    """Rebase only recorded managed folders with files in this account's staged restore."""
    index = staged / "file_history" / "index.sqlite"
    files = staged / contents.CHAT_FILES
    if not index.is_file() or not files.is_dir():
        return
    with closing(sqlite3.connect(index)) as conn, conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "backup_chat_workdirs" not in tables:
            return  # Older backups cannot distinguish a managed folder from a custom one.
        related = (
            "checkpoints",
            "workdir_state",
            "workdirs",
            "chat_workdirs",
            "attachment_writes",
            "trimmed_changes",
            "trimmed_writes",
        )
        conn.execute("BEGIN IMMEDIATE")
        saved = dict(conn.execute("SELECT chat_id, workdir FROM backup_chat_workdirs"))
        for chat in files.iterdir():
            thread = unquote(chat.name)
            old = saved.get(thread)
            if not old or not chat.is_dir():
                continue
            owners = conn.execute("SELECT chat_id FROM chat_workdirs WHERE workdir=?", (old,))
            if owners.fetchall() != [(thread,)]:
                continue
            names = {
                path.relative_to(chat).as_posix() for path in chat.rglob("*") if path.is_file()
            }
            tracked = conn.execute("SELECT rel_path FROM workdir_state WHERE workdir=?", (old,))
            if not any(name in names for (name,) in tracked.fetchall()):
                continue
            try:
                new = str(run_as(contents.account_context(account_id), _chat_folder, thread))
            except (OSError, ValueError):
                continue  # The file restore will report the unavailable destination.
            if new == old or any(
                conn.execute(f"SELECT 1 FROM {table} WHERE workdir=?", (new,)).fetchone()
                for table in related
                if table in tables
            ):
                continue  # Never merge two histories.
            for table in related:
                if table in tables:
                    conn.execute(f"UPDATE {table} SET workdir=? WHERE workdir=?", (new, old))
            # Another file can be there with the same time and size, so the next sync reads them all.
            conn.execute(
                "UPDATE workdir_state SET size=NULL WHERE workdir=? AND kind='blob'", (new,)
            )
        conn.execute("DROP TABLE backup_chat_workdirs")


def _add_file(source: Path, target: Path) -> None:
    if not same_path(os.path.realpath(target.parent), target.parent):
        raise OSError(f"{target.parent} is a link")
    target.parent.mkdir(parents = True, exist_ok = True)
    try:
        os.link(source, target)
    except FileExistsError:
        raise
    except OSError:
        copy = target.with_name(f".{uuid.uuid4().hex}.part")
        try:
            shutil.copy2(source, copy)
            os.rename(copy, target)
        finally:
            copy.unlink(missing_ok = True)


def _add_missing_files(
    source: Path, target: Path, annotated: set[str], restored: list[tuple[str]]
) -> bool:
    from core.library import _open_regular

    skipped = False
    for path in source.rglob("*"):
        if path.is_dir():
            continue
        relative = path.relative_to(source)
        place = target / relative
        item = f"sandbox:{source.name}:{relative.as_posix()}"
        try:
            if not os.path.lexists(place):
                _add_file(path, place)
            elif item in annotated:
                with _open_regular(str(place)) as here, path.open("rb") as saved:
                    if not _same_contents(here, saved):
                        continue
            if item in annotated:
                restored.append((item,))
        except (LookupError, OSError) as exc:
            logger.warning("restore.chat_file_left_out", error = str(exc))
            skipped = True
    return skipped


def _same_contents(here, saved) -> bool:
    while chunk := saved.read(1024 * 1024):
        if here.read(len(chunk)) != chunk:
            return False
    return not here.read(1)


class _Swap:
    def __init__(self, root: Path, marker: dict):
        self.root, self.marker = root, marker
        self.chat_files_skipped = marker.get("chat_files_skipped", False)
        # A server may have run on a half-finished swap, so what is in place can hold new work.
        self.resumed = marker["state"] != _STAGED
        self.staged = root / FOLDER / marker["token"]
        self.kept = root / marker["kept"] if marker.get("kept") else None

    def _save(self, **changes) -> None:
        self.marker.update(changes)
        _write_json(self.root / FOLDER / _MARKER, self.marker)

    def plan(self) -> None:
        media = bool(self.marker["includes_media"])
        accounts = list(self.marker["accounts"])
        if accounts:
            known = set(contents.managed_account_ids())
            accounts = [account_id for account_id in accounts if account_id in known]
        names = [
            contents.account_prefix(account_id) + name
            for account_id in (None, *accounts)
            for name in contents.item_names(media)
        ]
        for account_id in (None, *accounts):
            prefix = contents.account_prefix(account_id)
            locations = {}
            name = prefix + "studio.db"
            current, staged = self.root / name, self.staged / name
            if current.is_file() or staged.is_file():
                with closing(sqlite3.connect(staged, uri = True)) as conn, conn:
                    locations = _keep_current_settings(conn, current, media)
                _fold_log(current)
            try:
                _point_history_here(self.staged / prefix, account_id)
            except sqlite3.Error as exc:
                logger.warning("restore.history_not_moved", error = str(exc))
            self._plan_pronunciations(prefix, names, media, locations)
            self._plan_skills(prefix, names)
            # Older backups hold the jobs but not their goals: the ones that are here are the best there is.
            if not (self.staged / prefix / contents.AGENT_JOBS).is_dir():
                names.remove(prefix + contents.AGENT_JOBS)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        kept, copy = f"{KEPT_PREFIX}{stamp}", 1
        while os.path.lexists(self.root / kept):
            copy += 1
            kept = f"{KEPT_PREFIX}{stamp}-{copy}"
        self.kept = self.root / kept
        self._save(
            state = _SWAPPING,
            kept = kept,
            accounts = accounts,
            old = [
                part
                for name in names
                for part in _with_sidecars(name)
                if os.path.lexists(self.root / part)
            ],
            new = [name for name in names if os.path.lexists(self.staged / name)],
        )

    def _plan_pronunciations(
        self, prefix: str, names: list[str], media: bool, locations: dict
    ) -> None:
        from utils.paths import relocations

        name = prefix + contents.PRONUNCIATIONS
        staged = self.staged / name
        if staged.is_file() or (self.staged / prefix / contents.VOICE_DICTIONARY).is_file():
            return
        # A media swap also replaces the folder holding older dictionaries.
        if media and not (self.root / name).is_file():
            audio = self.root / prefix / "audio"
            if not prefix:
                audio = relocations.saved_location(locations.get("audio"), audio)
            source = contents.voice_dictionary(audio)
            if source is not None:
                scratch = staged.with_suffix(".tmp")
                shutil.copyfile(source, scratch)
                os.replace(scratch, staged)
                return
        names.remove(name)

    def _plan_skills(self, prefix: str, names: list[str]) -> None:
        name = prefix + "skills"
        folder = self.staged / name
        shared = None if prefix else contents.shared_skills(self.root)
        switches = prefix + "skill-overrides.json"
        current, saved = _switches(self.root / switches), _switches(self.staged / switches)
        merged = saved.copy()
        for skill, on in current.items():
            if on is False and skill not in saved and not (folder / skill).is_dir():
                merged[skill] = False
        if not folder.is_dir():
            names.remove(name)
        elif shared is not None:
            names.remove(name)
            for skill in folder.iterdir():
                if not os.path.lexists(shared / skill.name):
                    continue
                if skill.name in current:
                    merged[skill.name] = current[skill.name]
                else:
                    merged.pop(skill.name, None)
        elif (self.root / name).is_dir():
            _keep_left_out(self.root / name, folder, self.staged)
        if merged != saved:
            _write_json(self.staged / switches, merged)

    def _set_aside(self, name: str, *, old_may_remain: bool) -> None:
        for part in _with_sidecars(name):
            if not os.path.lexists(self.root / part):
                continue
            if (
                old_may_remain
                and part in self.marker["old"]
                and not os.path.lexists(self.kept / part)
            ):
                continue
            number = 1
            while os.path.lexists(self.kept / f"interrupted-{number}" / part):
                number += 1
            _move(self.root / part, self.kept / f"interrupted-{number}" / part)

    def _sync(self) -> None:
        for folder in (self.root, self.kept, self.staged):
            _sync_folder(folder)

    def forward(self) -> None:
        self._save(attempts = self.marker.get("attempts", 0) + 1)
        self.kept.mkdir(mode = 0o700, exist_ok = True)
        if all(os.path.lexists(self.staged / name) for name in self.marker["new"]):
            for name in self.marker["old"]:
                if os.path.lexists(self.root / name) and not os.path.lexists(self.kept / name):
                    _move(self.root / name, self.kept / name)
            self._sync()
        self._install(self.staged, self.marker["new"], old_may_remain = False)
        self._add_chat_files()

    def _add_chat_files(self) -> None:
        for account_id in (None, *self.marker["accounts"]):
            account = contents.account_context(account_id)
            prefix = contents.account_prefix(account_id)
            folder = self.staged / prefix / contents.CHAT_FILES
            if not folder.is_dir():
                continue
            with closing(sqlite3.connect(self.root / prefix / "studio.db")) as conn, conn:
                annotated = set(archive.chat_labels(conn))
                restored = []
                for chat in sorted(folder.iterdir()):
                    try:
                        target = run_as(account, _chat_folder, unquote(chat.name))
                        if _add_missing_files(chat, target, annotated, restored):
                            self.chat_files_skipped = True
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("restore.chat_files_left_out", error = str(exc))
                        self.chat_files_skipped = True
                if restored:
                    conn.executemany(
                        "UPDATE library_entries SET fingerprint = NULL WHERE item_id = ?", restored
                    )

    def add_shared_skills(self) -> Optional[str]:
        from core.inference.skills import _agents_root_linked

        folder, missed = contents.shared_skills(self.root), []
        if folder is None or not (self.staged / "skills").is_dir():
            return None
        for skill in sorted((self.staged / "skills").iterdir()):
            place = folder / skill.name
            scratch = folder / f".{skill.name}.{self.marker['token']}"
            if skill.name.startswith(".") or not skill.is_dir() or os.path.lexists(place):
                continue
            try:
                if _agents_root_linked(None):
                    raise OSError(f"{folder} is a link")
                folder.mkdir(mode = 0o700, parents = True, exist_ok = True)
                try:
                    os.rename(skill, place)
                except OSError:
                    shutil.rmtree(scratch, ignore_errors = True)
                    shutil.copytree(skill, scratch)
                    os.rename(scratch, place)
            except OSError as exc:
                logger.warning("restore.skill_not_added", name = skill.name, error = str(exc))
                shutil.rmtree(scratch, ignore_errors = True)
                missed.append(skill.name)
        _sync_folder(folder)
        if not missed:
            return None
        return f"These skills could not be added to {folder}: {', '.join(missed)}."

    def _install(self, source: Path, names: list[str], *, old_may_remain: bool) -> None:
        for name in names:
            if os.path.lexists(source / name):
                self._set_aside(name, old_may_remain = old_may_remain)
                _move(source / name, self.root / name)
        self._sync()

    def _try_save(self, **changes) -> None:
        # Renames need no space, so a full disk must not stop the old data from coming back.
        try:
            self._save(**changes)
        except OSError as exc:
            logger.warning("restore.marker_not_saved", error = str(exc))

    def back(self) -> None:
        self._try_save(state = _UNDOING)
        for name in self.marker["new"]:
            if not os.path.lexists(self.staged / name) and os.path.lexists(self.root / name):
                if self.resumed:
                    self._set_aside(name, old_may_remain = True)
                else:
                    _move(self.root / name, self.staged / name)
        self._sync()
        self._try_save(new = [])
        self._install(self.kept, self.marker["old"], old_may_remain = True)
        _remove_empty(self.kept)


def _remove_empty(folder: Path) -> None:
    for parent, _folders, _files in os.walk(folder, topdown = False):
        try:
            os.rmdir(parent)
        except OSError:
            pass


def _finish(
    root: Path,
    marker: dict,
    error: Optional[str],
    warning: Optional[str] = None,
) -> dict:
    result = {
        "name": marker.get("name"),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec = "seconds"),
        "ok": error is None,
        "error": error,
        "warning": warning,
        "previous_data": str(root / marker["kept"]) if error is None else None,
    }
    try:
        _write_json(root / FOLDER / _RESULT, result)
    except OSError as exc:
        logger.warning("restore.result_not_saved", error = str(exc))
    (root / FOLDER / _MARKER).unlink(missing_ok = True)
    _remove_staging(root)
    return result


def _release_databases() -> None:
    for name, module in list(sys.modules.items()):
        try:
            if name.endswith("storage.studio_db"):
                module.close_wal_keeper()
            elif name.endswith("storage.sqlite_gate"):
                module.forget_setup_state()
            elif name.endswith("utils.paths.relocations"):
                module.forget_cache()
            if "storage." in name and isinstance(getattr(module, "_schema_ready", None), set):
                module._schema_ready.clear()
        except Exception as exc:  # noqa: BLE001
            logger.warning("restore.release_failed", module = name, error = str(exc))


def _wait_for_others(other_instance: Callable[[], Optional[int]], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while other_instance() is not None:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)
    return True


def _apply(root: Path) -> Optional[dict]:
    marker = _marker(root)
    if marker is None:
        return None
    swap = _Swap(root, marker)
    if marker["state"] == _STAGED:
        try:
            swap.plan()
        except Exception as exc:  # noqa: BLE001 -- nothing has moved yet
            logger.error("restore.not_started", error = str(exc))
            return _finish(root, marker, _FAILED)
    try:
        if marker["state"] == _SWAPPING and marker.get("attempts", 0) < _MAX_ATTEMPTS:
            swap.forward()
            warning = swap.add_shared_skills()
            if swap.chat_files_skipped:
                note = "Some chat files could not be restored. Check the destination and try again."
                warning = f"{warning} {note}" if warning else note
            return _finish(root, marker, None, warning)
        logger.error("restore.gave_up", attempts = marker.get("attempts", 0))
    except Exception as exc:  # noqa: BLE001 -- any failure means the old data comes back
        logger.error("restore.swap_failed", error = str(exc))
    swap.back()
    return _finish(root, marker, _FAILED)


def apply_pending_restore(
    other_instance: Callable[[], Optional[int]] = lambda: None, wait_seconds: float = 20.0
) -> Optional[dict]:
    global startup_error
    try:
        root = studio_root()
        if not (root / FOLDER / _MARKER).exists():
            return None
        if not _wait_for_others(other_instance, wait_seconds):
            logger.warning("restore.waiting: another Unsloth is running from the same folder")
            return None
        from filelock import FileLock

        with FileLock(str(root / FOLDER / _LOCK), timeout = _LOCK_TIMEOUT_SECONDS):
            _release_databases()
            result = _apply(root)
            _release_databases()
        if result is not None:
            startup_error = result["error"]
            logger.info("restore.finished", ok = result["ok"], previous = result["previous_data"])
        return result
    except Exception as exc:  # noqa: BLE001
        logger.error("restore.failed", error = str(exc))
        startup_error = (
            "A restore could not be finished. Restart Unsloth to try again. Nothing was deleted: "
            f"data that is missing here is in a {KEPT_PREFIX}... folder in {studio_root()}."
        )
        return None
