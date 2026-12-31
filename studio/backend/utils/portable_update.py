# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Updates of a portable build: the new build is unpacked beside the old one, tried, then selected.

The running build is never changed, so a failure at any step leaves it as it was.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import sqlite3
import ssl
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import closing, contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional

from utils import portable
from utils.portable import PortableBuild

STAGING = ".new"
RELEASES_URL_ENV = "UNSLOTH_RELEASES_URL"
_CHECK_TTL_SECONDS = 60 * 60
_CHECK_FAILURE_TTL_SECONDS = 10 * 60
_TIMEOUT_SECONDS = 30
_CHUNK = 1024 * 1024
_SELF_TEST_TIMEOUT_SECONDS = 600
_VERSION = re.compile(r"v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?")

Progress = Callable[..., None]


class UpdateError(Exception):
    """The message is shown to the user."""


def _version_key(version: str) -> Optional[tuple]:
    match = _VERSION.fullmatch(version)
    if match is None:
        return None
    # As in release-desktop.yml: SemVer compares numbers as numbers, and puts them before words.
    suffix = [
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in (match[4] or "").split(".")
    ]
    return (*map(int, match.groups()[:3]), match[4] is None, suffix)


def _ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    try:
        # The bundled OpenSSL looks for certificates where its build machine had them.
        if not context.cert_store_stats()["x509_ca"]:
            import certifi
            context.load_verify_locations(certifi.where())
    except (ImportError, OSError, NotImplementedError):
        # NotImplementedError: utils.native_tls is on, whose context finds the certificates itself.
        pass
    return context


def _open(url: str, headers: Optional[dict[str, str]] = None):
    request = urllib.request.Request(
        url, headers = {"User-Agent": "unsloth-studio-update-check", **(headers or {})}
    )
    context = _ssl_context() if url.startswith("https:") else None
    return urllib.request.urlopen(request, timeout = _TIMEOUT_SECONDS, context = context)


def find_release(build: PortableBuild, releases: Any) -> Optional[dict[str, Any]]:
    """The newest published release that has this build's archive."""
    found = []
    for release in releases if isinstance(releases, list) else []:
        if not isinstance(release, dict) or release.get("draft") or release.get("prerelease"):
            continue
        tag = str(release.get("tag_name") or "")
        key = _version_key(tag)
        if key is None:
            continue
        version = tag.removeprefix("v")
        name = build.asset.replace("{version}", version)
        for asset in release.get("assets") or []:
            digest = str(asset.get("digest") or "")
            if asset.get("name") == name and digest.startswith("sha256:"):
                found.append(
                    (
                        key,
                        {
                            "version": version,
                            "name": name,
                            "url": asset.get("browser_download_url"),
                            "size": asset.get("size"),
                            "sha256": digest.removeprefix("sha256:"),
                        },
                    )
                )
    return max(found, key = lambda item: item[0])[1] if found else None


_check_lock = threading.Lock()
_checked: Optional[tuple[float, Optional[dict[str, Any]], Optional[str]]] = None


def latest_release(refresh: bool = False) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """(release, error), kept for an hour."""
    global _checked
    build = portable.portable_build()
    if build is None:
        return None, "Not a portable build."
    with _check_lock:
        if _checked and _checked[0] > time.monotonic() and not refresh:
            return _checked[1], _checked[2]
        url = (os.environ.get(RELEASES_URL_ENV) or "").strip() or (
            f"https://api.github.com/repos/{build.repo}/releases?per_page=30"
        )
        release, error = None, None
        try:
            with _open(url, {"Accept": "application/vnd.github+json"}) as response:
                release = find_release(build, json.load(response))
            if release is None:
                error = "No portable release was found."
        except (OSError, ValueError):
            error = "Could not reach GitHub to look for an update."
        ttl = _CHECK_TTL_SECONDS if release else _CHECK_FAILURE_TTL_SECONDS
        _checked = (time.monotonic() + ttl, release, error)
        return release, error


def is_newer(version: str, than: str) -> bool:
    new, old = _version_key(version), _version_key(than)
    return new is not None and old is not None and new > old


def _download(release: dict[str, Any], folder: Path, progress: Progress) -> Path:
    """An interrupted download continues at the next attempt."""
    folder.mkdir(parents = True, exist_ok = True)
    target = folder / release["name"]
    for entry in folder.iterdir():
        if entry != target:
            entry.unlink(missing_ok = True)
    digest = hashlib.sha256()
    have = 0
    if target.exists():
        with open(target, "rb") as handle:
            while chunk := handle.read(_CHUNK):
                digest.update(chunk)
                have += len(chunk)
    total = release.get("size") or 0
    if not total or have < total:
        headers = {"Range": f"bytes={have}-"} if have else {}
        with _open(release["url"], headers) as response:
            if have and response.status != 206:
                digest, have = hashlib.sha256(), 0
                target.unlink()
            with open(target, "ab") as handle:
                while chunk := response.read(_CHUNK):
                    handle.write(chunk)
                    digest.update(chunk)
                    have += len(chunk)
                    progress("download", have, total)
    if total and have < total:
        raise UpdateError("The download was interrupted. Try again to continue it.")
    if digest.hexdigest() != release["sha256"]:
        target.unlink(missing_ok = True)
        raise UpdateError("The downloaded file is damaged and was deleted. Try again.")
    return target


def _inside_app(name: str) -> Optional[tuple[str, str]]:
    """(build name, path below it) for a member of <top>/app/<build>/."""
    parts = PurePosixPath(name).parts
    if name.startswith("/") or "\\" in name or ".." in parts or ":" in name:
        raise UpdateError("The archive has an unsafe path in it.")
    if len(parts) < 4 or parts[1] != "app":
        return None
    return parts[2], "/".join(parts[3:])


@contextmanager
def _mounted(image: Path, point: Path):
    point.mkdir(parents = True, exist_ok = True)
    attach = ["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", str(point), str(image)]
    try:
        subprocess.run(attach, check = True, stdin = subprocess.DEVNULL, capture_output = True)
    except subprocess.CalledProcessError:
        raise UpdateError("The archive is damaged.") from None
    try:
        yield
    finally:
        subprocess.run(["hdiutil", "detach", "-force", str(point)], capture_output = True)


def _copy_from_image(image: Path, staging: Path, progress: Progress) -> str:
    point = staging.with_name(f"{staging.name}-image")
    with _mounted(image, point):
        found = list(point.glob("*/app/*/portable.json"))
        if len(found) != 1:
            raise UpdateError("This is not an Unsloth portable archive.")
        source = found[0].parent
        total = sum(len(files) for _, _, files in os.walk(source))
        done = 0

        def copy(old: str, new: str) -> str:
            nonlocal done
            done += 1
            if done % 200 == 0:
                progress("unpack", done, total)
            return shutil.copy2(old, new)

        shutil.copytree(source, staging, symlinks = True, copy_function = copy)
        name = source.name
    point.rmdir()
    return name


def _extract(archive: Path, staging: Path, progress: Progress) -> str:
    """Unpacks only <top>/app/<build>/ into staging and returns the build's name."""
    if archive.suffix == ".dmg":
        return _copy_from_image(archive, staging, progress)
    size = archive.stat().st_size
    names: set[str] = set()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            members = source.infolist()
            for index, member in enumerate(members):
                inside = _inside_app(member.filename)
                if inside is None or member.is_dir():
                    continue
                names.add(inside[0])
                target = staging / inside[1]
                target.parent.mkdir(parents = True, exist_ok = True)
                with source.open(member) as reader, open(target, "wb") as writer:
                    shutil.copyfileobj(reader, writer, _CHUNK)
                if index % 200 == 0:
                    progress("unpack", index, len(members))
    else:
        with open(archive, "rb") as raw, tarfile.open(fileobj = raw, mode = "r:gz") as source:
            for index, member in enumerate(source):
                inside = _inside_app(member.name)
                if inside is None:
                    continue
                names.add(inside[0])
                # Hard links name another member, which has moved; the build script writes none.
                if member.islnk():
                    raise UpdateError("The archive has a hard link in it.")
                member.name = inside[1]
                # The data filter refuses links and paths that leave staging, and devices.
                source.extract(member, staging, filter = "data")
                if index % 200 == 0:
                    progress("unpack", raw.tell(), size)
    if len(names) != 1:
        raise UpdateError("This is not an Unsloth portable archive.")
    return names.pop()


def _flush(folder: Path) -> None:
    """Before the switch, so that a power cut cannot leave a selected build with empty files."""
    if hasattr(os, "sync"):
        os.sync()
        return
    # Windows has nothing for a whole folder, and one flush per small file takes minutes.
    for path in folder.rglob("*"):
        if path.is_file() and path.stat().st_size >= _CHUNK:
            with open(path, "r+b") as handle:
                os.fsync(handle.fileno())


def _platform(target: str) -> str:
    return target.rsplit("-", 1)[0]


def _copy_database(source: Path, target: Path) -> None:
    """Not a file copy: rows can still be in the -wal file."""
    target.parent.mkdir(parents = True, exist_ok = True)
    # SQLite would let every account of the computer read it. auth.db holds secrets.
    os.close(os.open(target, os.O_CREAT | os.O_WRONLY, 0o600))
    with closing(sqlite3.connect(source)) as old, closing(sqlite3.connect(target)) as new:
        old.backup(new)


def _self_test(build: PortableBuild, staged: PortableBuild) -> None:
    """Starts the new build's code on copies of the databases, so it cannot change the real ones."""
    scratch = build.data / "tmp" / "update-test"
    shutil.rmtree(scratch, ignore_errors = True)
    try:
        studio = build.data / "studio"
        for database in portable.databases(build.data):
            copy = scratch / "studio" / database.relative_to(studio)
            try:
                _copy_database(database, copy)
            except sqlite3.OperationalError:
                raise
            except sqlite3.DatabaseError:
                # Damaged before the update, which the version in use tolerates too.
                copy.unlink(missing_ok = True)
        env = {**os.environ, portable.DATA_ENV: str(scratch)}
        windows = os.name == "nt"
        python = staged.app / "python" / ("python.exe" if windows else "bin/python3")
        code = "import studio.backend, sys; sys.path.insert(0, studio.backend.__path__[0]); "
        code += "from utils.portable_update import self_test; self_test()"
        result = subprocess.run(
            [str(python), "-P", "-s", "-B", "-c", code],
            env = env,
            cwd = scratch.parent,
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = _SELF_TEST_TIMEOUT_SECONDS,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode or "portable self-test passed" not in result.stdout:
            log = build.data / "studio" / "logs" / "update-test.log"
            log.parent.mkdir(parents = True, exist_ok = True)
            log.write_text(result.stdout, encoding = "utf-8")
            raise UpdateError(f"The new version does not start on this computer. Details: {log}")
    except subprocess.TimeoutExpired:
        raise UpdateError("The new version did not start in time.") from None
    finally:
        shutil.rmtree(scratch, ignore_errors = True)


def self_test() -> None:
    """Runs inside the new build: every import, the database migrations and llama-server."""
    build = portable.activate()
    if build is None or not os.environ.get(portable.DATA_ENV):
        raise SystemExit("Only for an update of a portable build.")
    import main  # noqa: F401
    from storage.studio_db import get_connection

    get_connection().close()
    server = build.bundled("llama.cpp") / "build" / "bin"
    server /= "Release/llama-server.exe" if os.name == "nt" else "llama-server"
    subprocess.run([str(server), "--version"], check = True, timeout = 120)
    print("portable self-test passed", flush = True)
    # Not a normal exit: the imports leave threads that would be waited for.
    sys.stdout.flush()
    os._exit(0)


def install(
    archive: Optional[Path] = None,
    release: Optional[dict[str, Any]] = None,
    progress: Progress = lambda *_: None,
) -> PortableBuild:
    """Installs a local archive, or downloads and installs a release. Returns the selected build."""
    build = portable.portable_build()
    if build is None:
        raise UpdateError("Not a portable build.")
    with portable.update_lock(build) as locked:
        if not locked:
            raise UpdateError("An update is already running.")
        staging = build.versions / STAGING
        try:
            shutil.rmtree(staging, ignore_errors = True)
            downloads = build.data / "cache" / "updates"
            if archive is None:
                archive = _download(release, downloads, progress)
            name = _extract(Path(archive), staging, progress)
            staged = portable.read_build(staging)
            if staged is None:
                raise UpdateError("This is not an Unsloth portable archive.")
            if _platform(staged.target) != _platform(build.target):
                raise UpdateError(f"This archive is for {staged.target}, not {build.target}.")
            if name in (build.app.name, portable.current_name(build)):
                raise UpdateError(f"{name} is already installed.")
            progress("check", 0, 0)
            _self_test(build, staged)
            target = build.versions / name
            if target.exists():
                shutil.rmtree(target)
            _flush(staging)
            portable.replace(staging, target)
            portable.switch_to(build, name)
            shutil.rmtree(downloads, ignore_errors = True)
            return portable.read_build(target)
        except urllib.error.URLError:
            raise UpdateError("Could not download the update. Check your connection.") from None
        except (tarfile.TarError, zipfile.BadZipFile, EOFError):
            raise UpdateError("The archive is damaged.") from None
        except sqlite3.Error as exc:
            raise UpdateError(f"The update failed: {exc}") from exc
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                raise UpdateError(f"There is not enough free space in {build.root}.") from None
            raise UpdateError(f"The update failed: {exc}") from exc
        finally:
            shutil.rmtree(staging, ignore_errors = True)


def roll_back() -> str:
    """Selects the build that ran before this one."""
    build = portable.portable_build()
    if build is None:
        raise UpdateError("Not a portable build.")
    with portable.update_lock(build) as locked:
        if not locked:
            raise UpdateError("An update is running.")
        previous = portable.previous_name(build)
        if not previous:
            raise UpdateError("There is no earlier version in this folder.")
        portable.switch_to(build, previous)
        return previous


_job_lock = threading.Lock()
_job: dict[str, Any] = {"state": "idle"}


def job_status() -> dict[str, Any]:
    with _job_lock:
        return dict(_job)


def _set_job(**values: Any) -> None:
    with _job_lock:
        _job.clear()
        _job.update(values)


def _run_job(release: dict[str, Any]) -> None:
    version = release["version"]

    def progress(phase: str, done: int, total: int) -> None:
        _set_job(state = "running", phase = phase, done = done, total = total, version = version)

    try:
        install(release = release, progress = progress)
        _set_job(state = "ready", version = version)
    except UpdateError as exc:
        _set_job(state = "error", message = str(exc), version = version)
    except Exception as exc:  # noqa: BLE001 - the page is polling for an answer
        _set_job(state = "error", message = f"The update failed: {exc}", version = version)


def start_job() -> dict[str, Any]:
    build = portable.portable_build()
    release, error = latest_release(refresh = True)
    with _job_lock:
        if _job["state"] in ("running", "ready"):
            return dict(_job)
        if release is None or build is None:
            return {"state": "error", "message": error}
        if not is_newer(release["version"], build.version):
            return {"state": "error", "message": "This is the newest version."}
        _job.clear()
        _job.update(state = "running", phase = "download", done = 0, total = release["size"] or 0)
        _job["version"] = release["version"]
    threading.Thread(target = _run_job, args = (release,), name = "portable-update").start()
    return job_status()
