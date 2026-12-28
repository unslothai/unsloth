# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows with Smart App Control: puts Unsloth's signed copies in the place of unsigned library files.

Most Python packages ship native files without a signature, and Smart App Control can refuse any of them on any
day. Our copies are the same files with a signature added. They are found by the SHA-256 of the unsigned file, so a
file that is not in the list, or that somebody changed, stays as it is. Stdlib only: Studio and the installers load
this file by path."""

import encodings.idna  # noqa: F401  a first import during a download could wait for a thread that waits for it
import hashlib
import io
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

LIST_URL = (
    "https://github.com/unslothai/unsloth/releases/download/Windows-signed-files/signed_files.json"
)
LIST_SECONDS = 24 * 3600
RETRY_SECONDS = 3600
NATIVE = (".pyd", ".dll", ".exe")
# torch_cuda.dll has 400 MB: only when Windows refused it. libtriton.pyd has 120.
LARGE = 130 * 1024 * 1024
_ATTEMPT = 600.0

_lock = threading.RLock()
_list = None
_done = {}
_failed = {}
_ready = {}


def smart_app_control_is_on():
    """Keep identical to import_fixes.py, which this file cannot import."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        key = r"SYSTEM\CurrentControlSet\Control\CI\Policy"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as policy:
            return winreg.QueryValueEx(policy, "VerifiedAndReputablePolicyState")[0] == 1
    except (ImportError, OSError):
        return False


def wanted():
    return (
        os.environ.get("UNSLOTH_SIGNED_FILES", "1").strip().lower() not in ("0", "false", "no")
        and smart_app_control_is_on()
    )


def _changed_by_signing(head):
    """Where a Windows library's header holds its checksum and its certificate table; None for any other file."""
    if head[:2] != b"MZ" or len(head) < 0x40:
        return None
    pe = struct.unpack_from("<I", head, 0x3C)[0]
    if head[pe : pe + 4] != b"PE\0\0":
        return None
    optional = pe + 24
    tables = optional + (112 if struct.unpack_from("<H", head, optional)[0] == 0x20B else 96)
    return optional + 64, tables + 32


def is_unsigned(path):
    """True only for a Windows library without a certificate table; an unreadable file counts as signed."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
        places = _changed_by_signing(head)
        return places is not None and struct.unpack_from("<I", head, places[1] + 4)[0] == 0
    except (OSError, struct.error):
        return False


def only_signed(old, new):
    """True when `new` is `old` with a certificate behind it and nothing else, so that a download can never bring code."""
    places = _changed_by_signing(old)
    if places is None:
        return False
    checksum, entry = places
    at, size = struct.unpack_from("<II", new, entry)
    old, new = memoryview(old), memoryview(new)
    return (
        at == len(old) + -len(old) % 8
        and at + size == len(new)
        and old[:checksum] == new[:checksum]
        and old[checksum + 4 : entry] == new[checksum + 4 : entry]
        and old[entry + 8 :] == new[entry + 8 : len(old)]
        and not any(new[len(old) : at])
    )


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _offline():
    return any(
        os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")
        for name in ("UV_OFFLINE", "HF_HUB_OFFLINE", "UNSLOTH_OFFLINE")
    )


def _fetch(
    url,
    size,
    seconds = 20.0,
):
    """At most `size` bytes. A slow or dead connection ends instead of holding an import."""
    until = time.monotonic() + max(seconds, size / 200_000)
    request = urllib.request.Request(url, headers = {"User-Agent": "unsloth"})
    out = io.BytesIO()
    with urllib.request.urlopen(request, timeout = seconds) as answer:
        while True:
            block = answer.read(1 << 18)
            if not block:
                return out.getvalue()
            out.write(block)
            if out.tell() > size:
                raise ValueError(f"{url} is longer than {size} bytes")
            if time.monotonic() > until:
                raise TimeoutError(url)


def _cache_file():
    home = os.environ.get("UNSLOTH_HOME") or os.path.join(os.path.expanduser("~"), ".unsloth")
    return os.path.join(home, "cache", "signed_files.json")


def _read_list(raw):
    data = json.loads(raw)
    if data.get("version") != 1:
        raise ValueError("unknown list")
    packs = data["packs"]
    # Two packs can hold the same unsigned file; either one's copy is right.
    names = {old: name for name, pack in packs.items() for old, _ in pack["files"].values()}
    return {"packs": packs, "names": names}


def _age(path):
    try:
        return time.time() - os.path.getmtime(path)
    except OSError:
        return float("inf")


def signed_list():
    """The newest list, at most one request a day; without a connection the last one, else none."""
    global _list
    with _lock:
        if _list is not None:
            return _list
        cache, old = _cache_file(), None
        tried = f"{cache}.tried"
        try:
            with open(cache, "rb") as f:
                old = _read_list(f.read())
        except (OSError, ValueError, KeyError):
            pass
        fresh = old is not None and _age(cache) < LIST_SECONDS
        if not fresh and not _offline() and _age(tried) > RETRY_SECONDS:
            try:
                os.makedirs(os.path.dirname(cache), exist_ok = True)
                # Before the request: a dead connection must cost one start its seconds, not every start.
                open(tried, "wb").close()
                raw = _fetch(os.environ.get("UNSLOTH_SIGNED_FILES_LIST") or LIST_URL, 1 << 24, 10.0)
                old = _read_list(raw)
                _write(cache, raw)
                os.unlink(tried)
            except Exception:
                pass
        _list = old or {"packs": {}, "names": {}}
        return _list


def _write(path, raw):
    part = f"{path}.{os.getpid()}.part"
    try:
        with open(part, "wb") as f:
            f.write(raw)
        try:
            os.replace(part, path)
        except PermissionError:
            # Loaded in some process: Windows lets it be renamed, not replaced.
            aside = f"{path}.{os.getpid()}.old"
            os.rename(path, aside)
            try:
                os.replace(part, path)
            except OSError:
                os.rename(aside, path)
                raise
    finally:
        try:
            os.unlink(part)
        except OSError:
            pass


def _pack_bytes(name, refused = False):
    """The checked zip file of one pack, or None. A failed pack is asked for again after ten minutes."""
    if time.monotonic() < _failed.get(name, 0.0) or _offline():
        return None
    # A connection that does not answer holds one import, not one per package and start.
    tried = f"{_cache_file()}.packs.tried"
    if not refused and _age(tried) < RETRY_SECONDS:
        return None
    pack = signed_list()["packs"][name]
    # Never from the installers: PowerShell 5.1 ends a program that writes to stderr.
    if refused and pack["size"] > LARGE and sys.stderr is not None:
        print(
            f"Unsloth: Windows refused a library. Fetching our signed copy ({pack['size'] / 1e6:.0f} MB), once.",
            file = sys.stderr,
            flush = True,
        )
    try:
        raw = _fetch(pack["url"], pack["size"])
        if hashlib.sha256(raw).hexdigest() != pack["sha256"]:
            raise ValueError(f"{name}: wrong checksum")
    except Exception as error:
        _failed[name] = time.monotonic() + _ATTEMPT
        if isinstance(error, OSError) and not isinstance(error, urllib.error.HTTPError):
            try:
                open(tried, "wb").close()
            except OSError:
                pass
        return None
    try:
        os.unlink(tried)
    except OSError:
        pass
    return raw


def _open_pack(name, refused):
    raw = _ready.pop(name, None) or _pack_bytes(name, refused)
    return zipfile.ZipFile(io.BytesIO(raw)) if raw else None


def _stamp(path):
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns


def _put_pack(site, name, refused):
    """Every file of the pack below `site` that is still the unsigned original."""
    changed, files, zipped = [], signed_list()["packs"][name]["files"], None
    for member, (old, new) in files.items():
        path = os.path.join(site, *member.split("/"))
        try:
            stamp = _stamp(path)
            if not is_unsigned(path) or _sha256(path) != old:
                continue
            zipped = zipped or _open_pack(name, refused)
            if zipped is None:
                break
            raw = zipped.read(member)
            with open(path, "rb") as f:
                if hashlib.sha256(raw).hexdigest() != new or not only_signed(f.read(), raw):
                    continue
            _write(path, raw)
            os.utime(path, ns = (stamp[1], stamp[1]))
            _done[path] = _stamp(path)
            changed.append(path)
        except Exception:  # in use, read-only, no longer there: next time
            continue
    return changed


def cover(paths, refused = False):
    """Puts the signed copies in the place of unsigned files that have one, a whole package at a time. Never raises."""
    changed = []
    with _lock:
        for path in paths:
            try:
                path = os.path.abspath(path)
                stamp = _stamp(path)
                if _done.get(path) == stamp:
                    continue
                _done[path] = stamp
                if not is_unsigned(path):
                    continue
                name = signed_list()["names"].get(_sha256(path))
                if name is None:
                    continue
                here = path.replace("\\", "/").lower()
                for member in signed_list()["packs"][name]["files"]:
                    if here.endswith("/" + member.lower()):
                        put = _put_pack(path[: -len(member) - 1], name, refused)
                        changed.extend(put)
                        if not put:
                            del _done[path]  # no connection or in use
                        break
            except Exception:
                continue
    return changed


def native_files(folder):
    """Every library below a folder up to LARGE, without the leftovers of a replacement."""
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            try:
                if name.lower().endswith(NATIVE) and os.path.getsize(path) <= LARGE:
                    yield path
            except OSError:
                continue


def before_load(file, refused = False):
    """For the import hooks, before Windows judges `file`. True when it, or a file beside it, was replaced."""
    try:
        if not file or not wanted() or not os.path.isfile(file):
            return False
        path = os.path.abspath(file)
        if not refused and os.path.getsize(path) > LARGE:
            return False
        return bool(cover([path], refused))
    except Exception:
        return False


def main(folders):
    """`python _windows_signed_files.py FOLDER...`: for the installers. Always ends with 0."""
    if not wanted():
        return 0
    start, files = time.monotonic(), []
    for folder in folders:
        files.extend(native_files(folder))
    try:
        names = signed_list()["names"]
        packs = {names.get(_sha256(path)) for path in files if is_unsigned(path)} - {None}
        with ThreadPoolExecutor(6) as pool:
            _ready.update(zip(packs, pool.map(_pack_bytes, packs)))
    except Exception:
        pass
    changed = cover(files)
    left = sum(is_unsigned(path) for path in files)
    print(
        f"{len(changed)} library files replaced by signed copies in {time.monotonic() - start:.0f} s, "
        f"{left} without a signature left"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
