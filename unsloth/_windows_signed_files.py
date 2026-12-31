# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Swaps unsigned Windows libraries for Unsloth's signed copies, matched by SHA-256. Stdlib only: loaded by path."""

import encodings.idna  # noqa: F401  a first import during a download can deadlock
import glob
import hashlib
import io
import json
import os
import ssl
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
# Bigger files are fetched only after a refusal: torch_cuda.dll is 400 MB, libtriton.pyd 120.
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
    """Offsets of a Windows library's checksum and certificate-table entry; None for other files."""
    if head[:2] != b"MZ" or len(head) < 0x40:
        return None
    pe = struct.unpack_from("<I", head, 0x3C)[0]
    if head[pe : pe + 4] != b"PE\0\0":
        return None
    optional = pe + 24
    tables = optional + (112 if struct.unpack_from("<H", head, optional)[0] == 0x20B else 96)
    return optional + 64, tables + 32


def is_unsigned(path):
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
        places = _changed_by_signing(head)
        return places is not None and struct.unpack_from("<I", head, places[1] + 4)[0] == 0
    except (OSError, struct.error):
        return False


def only_signed(old, new):
    """True when `new` is `old` plus a certificate and nothing else, so a download cannot bring code."""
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


def _open(
    url,
    seconds,
    context = None,
):
    # Built for each try: urllib rewrites a request that went through a proxy.
    request = urllib.request.Request(url, headers = {"User-Agent": "unsloth"})
    try:
        return urllib.request.urlopen(request, timeout = seconds, context = context)
    except urllib.error.URLError as error:
        if context is not None or not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        context = _windows_check()
        if context is None:
            raise
    return _open(url, seconds, context)


def _windows_check():
    """Python trips over expired certificates left in the store; Windows itself does not."""
    package = os.path.dirname(os.path.abspath(__file__))
    vendor = os.path.join(os.path.dirname(package), "studio", "backend", "vendor")
    try:
        if vendor not in sys.path:
            sys.path.append(vendor)
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return None


def _fetch(
    url,
    size,
    seconds = 20.0,
):
    until = time.monotonic() + max(seconds, size / 200_000)
    out = io.BytesIO()
    with _open(url, seconds) as answer:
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
    names = {}
    for name, pack in packs.items():
        for member, (old, _) in pack["files"].items():
            names.setdefault(old, []).append((name, member))
    return {"packs": packs, "names": names}


def _age(path):
    try:
        return time.time() - os.path.getmtime(path)
    except OSError:
        return float("inf")


def signed_list():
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
                # Before the request, so a dead connection costs one start only.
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
            # A loaded library can be renamed, not replaced.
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


def _kept_copy(site, member, new):
    """The installers set the old environment aside as <name>.rollback.*: its signed copies need no download."""
    environment = os.path.dirname(os.path.dirname(site))
    for old in glob.glob(glob.escape(environment) + ".rollback.*"):
        path = os.path.join(old, os.path.relpath(site, environment), *member.split("/"))
        try:
            # Read once: a finished update deletes that environment while the first start runs.
            with open(path, "rb") as f:
                raw = f.read()
        except OSError:
            continue
        if hashlib.sha256(raw).hexdigest() == new:
            return raw
    return None


def _put_pack(site, name, refused):
    changed, files, zipped = [], signed_list()["packs"][name]["files"], None
    for member, (old, new) in files.items():
        path = os.path.join(site, *member.split("/"))
        try:
            stamp = _stamp(path)
            if not is_unsigned(path) or _sha256(path) != old:
                continue
            raw = _kept_copy(site, member, new)
            if raw is None:
                zipped = zipped or _open_pack(name, refused)
                if zipped is None:
                    continue
                raw = zipped.read(member)
            with open(path, "rb") as f:
                if hashlib.sha256(raw).hexdigest() != new or not only_signed(f.read(), raw):
                    continue
            _write(path, raw)
            os.utime(path, ns = (stamp[1], stamp[1]))
            _done[path] = _stamp(path)
            changed.append(path)
        except Exception:
            continue
    return changed


def _pack_of(path):
    """Two packages can hold the same library, so its place decides as well as its hash."""
    here = path.replace("\\", "/").lower()
    for name, member in signed_list()["names"].get(_sha256(path), ()):
        if here.endswith("/" + member.lower()):
            return name, member
    return None, None


def cover(paths, refused = False):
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
                name, member = _pack_of(path)
                if name is None:
                    continue
                put = _put_pack(path[: -len(member) - 1], name, refused)
                changed.extend(put)
                if not put:
                    del _done[path]
            except Exception:
                continue
    return changed


def native_files(folder):
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            try:
                if name.lower().endswith(NATIVE) and os.path.getsize(path) <= LARGE:
                    yield path
            except OSError:
                continue


def before_load(file, refused = False):
    try:
        if not file or not wanted() or not os.path.isfile(file):
            return False
        path = os.path.abspath(file)
        if not refused and os.path.getsize(path) > LARGE:
            return False
        return bool(cover([path], refused))
    except Exception:
        return False


def _files_of(package):
    import importlib.metadata
    try:
        files = importlib.metadata.distribution(package).files or ()
        found = [str(file.locate()) for file in files if str(file).lower().endswith(NATIVE)]
    except importlib.metadata.PackageNotFoundError:
        return []
    return [path for path in found if os.path.isfile(path)]


def main(places):
    """Folders and package names. A package gets its large files too: the installers try it once, then remove it."""
    if not wanted():
        return 0
    start, files = time.monotonic(), []
    for place in places:
        by_name = os.path.basename(place) == place
        files.extend(_files_of(place) if by_name else native_files(place))
    try:
        packs = set()
        for path in files:
            name, member = _pack_of(path) if is_unsigned(path) else (None, None)
            if name:
                new = signed_list()["packs"][name]["files"][member][1]
                if _kept_copy(path[: -len(member) - 1], member, new) is None:
                    packs.add(name)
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
