# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Make packages_distributions() cheap and reuse it while `import unsloth` runs. Stdlib only: Studio loads this file by path."""

import csv
import importlib.metadata as _metadata
import os
import re
import sys
import threading
import types

__all__ = ["install", "uninstall"]

_lock = threading.Lock()


def _fingerprint():
    entries = []
    for entry in list(sys.path):
        root = entry
        try:
            if not entry:
                root = os.getcwd()
            mtime = os.stat(root).st_mtime_ns
        except (OSError, TypeError, ValueError):
            mtime = None
        entries.append((entry, root, mtime))
    finders = tuple(
        id(finder)
        for finder in list(sys.meta_path)
        if getattr(finder, "find_distributions", None) is not None
    )
    return (tuple(entries), finders)


def _copy(mapping):
    return {name: list(dists) for name, dists in mapping.items()}


# Older Pythons also name what a RECORD lists and the disk does not have.
_SKIPS_MISSING = sys.version_info >= (3, 12)
_NAME = re.compile(r"^name:[ \t]*([\w.-]+)[ \t]*$", re.IGNORECASE)


class _Distribution:
    """A distribution with the two answers packages_distributions() needs, without its stat of every installed file
    and its email parse of METADATA per package."""

    def __init__(self, dist):
        self._dist = dist

    def __getattr__(self, name):
        return getattr(self._dist, name)

    @property
    def files(self):
        # Top level names come from the first folder, the file's suffix and, outside folders, the whole name: one
        # existing file of each kind stands for the rest.
        record = self._dist.read_text("RECORD")
        if not record:
            return self._dist.files
        seen, files = set(), []
        for row in csv.reader(record.splitlines()):
            folder, inside, rest = row[0].partition("/")
            kind = (folder, os.path.splitext(rest)[1]) if inside and folder != "." else row[0]
            if kind not in seen:
                path = _metadata.PackagePath(row[0])
                if not _SKIPS_MISSING or self._dist.locate_file(path).exists():
                    seen.add(kind)
                    files.append(path)
        return files

    @property
    def metadata(self):
        if "_named" not in self.__dict__:
            headers = (self._dist.read_text("METADATA") or "").partition("\n\n")[0]
            names = [x for x in map(_NAME.match, headers.splitlines()) if x]
            self._named = {"Name": names[0][1]} if len(names) == 1 else self._dist.metadata
        return self._named


def _scan(original):
    """original(), run by Python's own code on the cheaper distributions."""
    if getattr(original, "__module__", None) != _metadata.__name__ or not isinstance(
        original, types.FunctionType
    ):
        return original()
    names = dict(
        vars(_metadata), distributions = lambda: map(_Distribution, _metadata.distributions())
    )
    return types.FunctionType(original.__code__, names, closure = original.__closure__)()


def _live(scope):
    if not scope["open"]:
        return False
    owner = scope["owner"]
    # A failed import drops its module from sys.modules; uninstall never ran.
    return owner is None or sys.modules.get(scope["name"]) is owner


def _close(wrapper):
    wrapper._unsloth_metadata_scope["open"] = False
    wrapper._unsloth_metadata_cache[0] = None
    if getattr(_metadata, "packages_distributions", None) is wrapper:
        restored = wrapper.__wrapped__
        _metadata.packages_distributions = restored
        # An outer window that closed while this one was on top.
        scope = getattr(restored, "_unsloth_metadata_scope", None)
        if scope is not None and not _live(scope):
            _close(restored)


def install(owner = None):
    with _lock:
        original = getattr(_metadata, "packages_distributions", None)
        # Left by an earlier import that raised: never stack on it.
        scope = getattr(original, "_unsloth_metadata_scope", None)
        if scope is not None and not _live(scope):
            _close(original)
            original = getattr(_metadata, "packages_distributions", None)
        if original is None:
            return None
        cache = [None]
        scope = {
            "open": True,
            "owner": owner,
            "name": getattr(owner, "__name__", None),
        }

        def packages_distributions():
            if not _live(scope):
                with _lock:
                    _close(packages_distributions)
                return original()
            key = _fingerprint()
            with _lock:
                hit = cache[0]
            if hit is not None and hit[0] == key:
                return _copy(hit[1])
            result = _scan(original)
            # Keyed on the state before the call: a change while it ran misses next time.
            with _lock:
                if scope["open"]:
                    cache[0] = (key, _copy(result))
            return result

        packages_distributions.__wrapped__ = original
        packages_distributions.__doc__ = getattr(original, "__doc__", None)
        packages_distributions._unsloth_metadata_cache = cache
        packages_distributions._unsloth_metadata_scope = scope
        _metadata.packages_distributions = packages_distributions
        return packages_distributions


def uninstall(token):
    """Restore the original unless something wrapped it since; the wrapper stops caching either way."""
    if token is None:
        return
    with _lock:
        _close(token)
